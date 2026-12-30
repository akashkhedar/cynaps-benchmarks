"""Compare frozen encoder representations on matched regions before MIL fitting."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

CONDITIONS=("baseline","hematoxylin_high","eosin_high","blur","half_resolution","jpeg50","double_field")

def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def main():
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,default=Path("results"));a=p.parse_args()
    folders=[a.results/"small",a.results/"medium"]
    meta=[json.loads((f/"metadata.json").read_text()) for f in folders]
    common=set.intersection(*[{e["slide_id"] for e in m["completed"] if e["split"]!="train"} for m in meta])
    rows=[];summary={}
    for f,m in zip(folders,meta):
        datasets={}
        for e in m["completed"]:
            slide=e["slide_id"]
            if slide not in common:continue
            with np.load(folders[0]/f"{slide}.npz",allow_pickle=False) as d0,np.load(folders[1]/f"{slide}.npz",allow_pickle=False) as d1:
                if not np.array_equal(d0["coordinates"],d1["coordinates"]):
                    raise ValueError(f"Coordinate mismatch: {slide}")
            with np.load(f/f"{slide}.npz",allow_pickle=False) as data:
                base=normalize(data["baseline"])
                for c in CONDITIONS:
                    shifted=normalize(data[c])
                    sim=np.sum(base*shifted,axis=1)
                    pairwise=shifted@base.T
                    retrieval=np.argmax(pairwise,axis=1)==np.arange(len(base))
                    bag_cos=float(np.dot(base.mean(0),shifted.mean(0))/max(np.linalg.norm(base.mean(0))*np.linalg.norm(shifted.mean(0)),1e-12))
                    rows.append(dict(encoder=f.name,dataset=e["dataset"],slide_id=slide,condition=c,
                                     regions=len(base),mean_cosine=float(sim.mean()),p10_cosine=float(np.quantile(sim,.1)),
                                     same_region_top1=float(retrieval.mean()),bag_mean_cosine=bag_cos))
        sub=[r for r in rows if r["encoder"]==f.name]
        for dataset in sorted({r["dataset"] for r in sub}):
            datasets[dataset]={}
            for c in CONDITIONS:
                s=[r for r in sub if r["dataset"]==dataset and r["condition"]==c]
                datasets[dataset][c]={"slides":len(s),"regions":sum(v["regions"] for v in s),
                                      **{k:float(np.mean([v[k] for v in s])) for k in ("mean_cosine","p10_cosine","same_region_top1","bag_mean_cosine")}}
        summary[f.name]={"model":m["model"],"weights_sha256":m["model_sha256"],"feature_dim":m["feature_dim"],"datasets":datasets}
    if not rows:raise ValueError("No common held-out slides")
    with (a.results/"encoder_regions.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (a.results/"encoder_summary.json").write_text(json.dumps({"common_slides":sorted(common),"conditions":list(CONDITIONS),"models":summary,
             "interpretation":"Frozen representation similarity and same-region retrieval within each slide, not diagnostic accuracy; both models are prostate-pretrained HistoEncoder variants."},indent=2))
    print("ENCODERS",len(common),"slides",len(rows),"aggregated rows")

if __name__=="__main__":main()
