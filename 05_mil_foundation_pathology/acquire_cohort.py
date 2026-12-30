"""Select disjoint CAMELYON16 training and holdout slides from the official catalog."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
import xml.etree.ElementTree as ET
import requests

ROOT=Path("inputs")
V2=next(p for p in (Path("../pathology_v2"),Path("../04_whole_slide_pathology")) if (p/"wsi.py").is_file())/"inputs"
S3="https://camelyon-dataset.s3.amazonaws.com/CAMELYON16"
NS={"s":"http://s3.amazonaws.com/doc/2006-03-01/"}

def catalog(prefix):
    p=ROOT/f"{prefix}_catalog.xml"
    if not p.exists():
        r=requests.get("https://camelyon-dataset.s3.amazonaws.com/",params={"list-type":"2","prefix":f"CAMELYON16/images/{prefix}_","max-keys":1000},timeout=60);r.raise_for_status();p.write_bytes(r.content)
    return {Path(e.find("s:Key",NS).text).name:int(e.find("s:Size",NS).text) for e in ET.parse(p).getroot().findall("s:Contents",NS)}

def select(train_per=2,test_per=1):
    reference=list(csv.DictReader((V2/"camelyon_reference.csv").open()))
    checksums={line.split()[-1].lstrip("*").split("/")[-1]:line.split()[0] for line in (V2/"camelyon_checksums.md5").read_text().splitlines() if len(line.split())>=2 and "images/" in line}
    sizes={**catalog("normal"),**catalog("tumor"),**catalog("test")}
    previous=json.loads((V2/"selected.json").read_text())
    out=[{**e,"split":"test","path":str((V2/"slides"/e["filename"]))} for e in previous if e["dataset"]=="CAMELYON16"]
    out += [{**e,"split":"external_unlabelled","path":str((V2/"slides"/e["filename"]))} for e in previous if e["dataset"]=="TCGA-LUAD"]
    existing={e["filename"] for e in out}
    for center in ("0","1"):
        for cls in ("normal","tumor"):
            for split,count in (("train",train_per),("test",test_per)):
                candidates=[r for r in reference if r["center"]==center and r["type"]==cls and r["image"] in sizes and r["image"] not in existing and (r["image"].startswith("test_")==(split=="test"))]
                # Training positives are macro-metastatic to reduce missed-lesion risk in sparse weak-label bags.
                if cls=="tumor" and split=="train":
                    candidates=[r for r in candidates if r["class"]=="macro"]
                for r in sorted(candidates,key=lambda x:sizes[x["image"]])[:count]:
                    name=r["image"];existing.add(name)
                    out.append(dict(dataset="CAMELYON16",slide_id=Path(name).stem,patient=Path(name).stem,center=center,label=int(cls=="tumor"),lesion_class=r["class"],filename=name,size=sizes[name],md5=checksums[name],url=f"{S3}/images/{name}",annotation="",split=split,path=str(ROOT/"slides"/name)))
    return out

def fetch(entry):
    path=Path(entry["path"])
    if not path.is_file() or path.stat().st_size!=entry["size"]:
        path=ROOT/"slides"/entry["filename"]
    if path.exists() and path.stat().st_size==entry["size"]:
        with path.open("rb") as f:
            if hashlib.file_digest(f,"md5").hexdigest()==entry["md5"]:
                print("VERIFIED",entry["split"],entry["slide_id"],flush=True);return
        raise ValueError(f"MD5 mismatch: {path}")
    path.parent.mkdir(parents=True,exist_ok=True)
    command=[shutil.which("curl") or "curl.exe","-fL","-C","-","--retry","3","--retry-delay","3","--connect-timeout","30","--speed-time","45","--speed-limit","1024","-o",str(path),entry["url"]]
    subprocess.run(command,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"md5").hexdigest()!=entry["md5"]:
            raise ValueError(f"MD5 mismatch: {path}")
    print("VERIFIED",entry["split"],entry["slide_id"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--train-per-stratum",type=int,default=2); p.add_argument("--additional-test-per-stratum",type=int,default=1); p.add_argument("--workers",type=int,default=4);p.add_argument("--manifest",type=Path);p.add_argument("--catalog-only",action="store_true");p.add_argument("--original-only",action="store_true");a=p.parse_args()
    ROOT.mkdir(exist_ok=True); entries=json.loads(a.manifest.read_text()) if a.manifest else select(a.train_per_stratum,a.additional_test_per_stratum)
    (ROOT/"cohort.json").write_text(json.dumps(entries,indent=2)); print("Download requirements",[(e["split"],e["slide_id"],round(e["size"]/1e6)) for e in entries],flush=True)
    if not a.catalog_only:
        downloads=[e for e in entries if not a.original_only or e["path"].startswith("../pathology_v2/")]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(fetch,downloads))
