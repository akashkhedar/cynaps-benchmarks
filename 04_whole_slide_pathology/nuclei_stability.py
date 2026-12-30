"""Unlabelled nuclei mask stability on a fixed set of native WSI patches."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from model import CONDITIONS, transform


def instance_f1(base, shifted):
    a,ai=np.unique(base,return_inverse=True); b,bi=np.unique(shifted,return_inverse=True)
    both=(base.ravel()>0)&(shifted.ravel()>0)
    ac=np.bincount(ai); bc=np.bincount(bi)
    pairs,common=np.unique(np.stack((ai[both],bi[both]),axis=1),axis=0,return_counts=True)
    iou=common/(ac[pairs[:,0]]+bc[pairs[:,1]]-common)
    na=int((a>0).sum()); nb=int((b>0).sum())
    denom=(na+nb)/2
    matched=iou[iou>.5]
    return (len(matched)/denom if denom else 1.,na,nb)


def main():
    from stardist.models import StarDist2D
    from csbdeep.utils import normalize
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--patches",type=int,default=4)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    summary=json.loads((a.results/"summary.json").read_text())
    d=a.model.resolve()
    net=StarDist2D(None,name=d.name,basedir=str(d.parent))
    rows=[]
    if a.resume and (a.results/"nuclei_cases.csv").exists():
        hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir() if f.is_file()}
        previous=json.loads((a.results/"nuclei_summary.json").read_text())
        if previous["hashes"]!=hashes:
            raise ValueError("Nuclei checkpoint differs from prior result")
        with (a.results/"nuclei_cases.csv").open(newline="",encoding="utf8") as fp:
            for row in csv.DictReader(fp):
                for key in ("consistency_dice","instance_consistency_f1"):
                    row[key]=float(row[key])
                for key in ("baseline_count","shifted_count","count_delta"):
                    row[key]=int(row[key])
                rows.append(row)
    valid_slides={s["slide_id"] for s in summary["slides"]}
    rows=[r for r in rows if r["slide_id"] in valid_slides]
    for slide in summary["slides"]:
        files=sorted((a.results/slide["slide_id"]).glob("native_*.png"))[:a.patches]
        if len([r for r in rows if r["slide_id"]==slide["slide_id"]])==len(files)*(len(CONDITIONS)-1):
            print("REUSE NUCLEI",slide["slide_id"],flush=True)
            continue
        rows=[r for r in rows if r["slide_id"]!=slide["slide_id"]]
        for f in files:
            rgb=np.asarray(Image.open(f).convert("RGB"))
            base=None
            for condition in CONDITIONS[:-1]:
                image=transform(rgb,condition)
                shifted=net.predict_instances(normalize(image,1,99.8,axis=(0,1)),verbose=False)[0]
                if base is None: base=shifted
                truth=base>0; pred=shifted>0
                denom=int(truth.sum()+pred.sum())
                dice=2*int((truth&pred).sum())/denom if denom else 1.
                f1,n_base,n_shift=instance_f1(base,shifted)
                rows.append(dict(dataset=slide["dataset"],slide_id=slide["slide_id"],patch=f.stem,condition=condition,
                                 consistency_dice=dice,instance_consistency_f1=f1,baseline_count=n_base,shifted_count=n_shift,
                                 count_delta=n_shift-n_base))
        print("NUCLEI",slide["slide_id"],len(files),flush=True)
    if not rows: raise RuntimeError("No WSI regions for nuclei stability")
    with (a.results/"nuclei_cases.csv").open("w",newline="",encoding="utf8") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result={}
    for dataset in sorted(set(r["dataset"] for r in rows)):
        result[dataset]={}
        for condition in CONDITIONS[:-1]:
            r=[x for x in rows if x["dataset"]==dataset and x["condition"]==condition]
            result[dataset][condition]={"patches":len(r),"mean_consistency_dice":float(np.mean([x["consistency_dice"] for x in r])),
                                         "mean_instance_consistency_f1":float(np.mean([x["instance_consistency_f1"] for x in r])),
                                         "empty_baseline_patches":sum(x["baseline_count"]==0 for x in r),
                                         "mean_absolute_count_change":float(np.mean([abs(x["count_delta"]) for x in r]))}
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir() if f.is_file()}
    (a.results/"nuclei_summary.json").write_text(json.dumps({"model":"StarDist 2D_versatile_he","hashes":hashes,"datasets":result,"note":"Agreement with the same model's baseline mask, not accuracy against biological ground truth."},indent=2),encoding="utf8")

if __name__=="__main__": main()
