"""Acquire a deterministic whole-slide pilot using official public endpoints."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

ROOT=Path("inputs")
CURL=shutil.which("curl") or shutil.which("curl.exe")
S3="https://camelyon-dataset.s3.amazonaws.com/CAMELYON16"


def select():
    ns={"s":"http://s3.amazonaws.com/doc/2006-03-01/"}
    sizes={Path(e.find("s:Key",ns).text).name:int(e.find("s:Size",ns).text)
           for e in ET.parse(ROOT/"s3_CAMELYON16_images_test_.xml").getroot().findall("s:Contents",ns)}
    checksums={Path(line.split()[-1].lstrip("*")).name:line.split()[0] for line in
               (ROOT/"camelyon_checksums.md5").read_text().splitlines() if len(line.split())>=2}
    with (ROOT/"camelyon_reference.csv").open() as stream:
        reference=list(csv.DictReader(stream))
    entries=[]
    for center in ("0","1"):
        for cls in ("normal","tumor"):
            candidates=[x for x in reference if x["type"]==cls and x["center"]==center and x["image"] in sizes]
            item=min(candidates,key=lambda row:sizes[row["image"]])
            name=item["image"]
            entries.append(dict(dataset="CAMELYON16",slide_id=Path(name).stem,patient=Path(name).stem,
                                center=center,label=int(cls=="tumor"),filename=name,size=sizes[name],md5=checksums[name],
                                url=f"{S3}/images/{name}",
                                annotation=f"{S3}/annotations/{Path(name).stem}.xml" if cls=="tumor" else ""))
    luad=json.loads((ROOT/"gdc_luad.json").read_text())["data"]["hits"]
    selected=set()
    for item in sorted(luad,key=lambda r:r["file_size"]):
        if not (20_000_000<=item["file_size"]<=120_000_000):
            continue
        patient=item["cases"][0]["submitter_id"]
        if patient in selected:
            continue
        selected.add(patient)
        entries.append(dict(dataset="TCGA-LUAD",slide_id=item["file_name"].split(".")[0],patient=patient,center="",
                            label=None,filename=item["file_name"],size=item["file_size"],md5=item["md5sum"],
                            url=f"https://api.gdc.cancer.gov/data/{item['file_id']}",annotation=""))
        if len(selected)==6:
            break
    return entries


def fetch(item):
    name=item["filename"]
    slide_id=item["slide_id"]
    if Path(name).name!=name or Path(slide_id).name!=slide_id:
        raise ValueError("Manifest filenames must be plain basenames")
    if not item["url"].startswith((S3+"/images/","https://api.gdc.cancer.gov/data/")):
        raise ValueError("Unexpected slide source")
    target=ROOT/"slides"/name
    target.parent.mkdir(exist_ok=True)
    if not target.exists() or target.stat().st_size!=item["size"]:
        subprocess.run([CURL,"-fL","-C","-","--retry","4","--retry-delay","3","--connect-timeout","30",
                        "--speed-time","30","--speed-limit","1024","-o",str(target),item["url"]],check=True)
    if target.stat().st_size!=item["size"]:
        raise ValueError(f"Wrong size: {target}")
    with target.open("rb") as fp:
        if hashlib.file_digest(fp,"md5").hexdigest()!=item["md5"]:
            raise ValueError(f"Wrong MD5: {target}")
    if item["annotation"]:
        if not item["annotation"].startswith(S3+"/annotations/"):
            raise ValueError("Unexpected annotation source")
        annotation=ROOT/"slides"/(slide_id+".xml")
        if not annotation.exists():
            subprocess.run([CURL,"-fsSL","--retry","3","-o",str(annotation),item["annotation"]],check=True)
    print("READY",item["dataset"],slide_id,target.stat().st_size,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path,help="Use exact archived selection instead of refreshing catalog")
    args=parser.parse_args()
    if not CURL:
        raise RuntimeError("curl is required")
    ROOT.mkdir(exist_ok=True)
    entries=json.loads(args.manifest.read_text()) if args.manifest else select()
    (ROOT/"selected.json").write_text(json.dumps(entries,indent=2))
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(fetch,entries))


if __name__=="__main__":
    main()
