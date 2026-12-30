"""Train matched ABMIL/CLAM heads, evaluate held-out bags and paired perturbations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from mil import fit,score

CONDITIONS=("baseline","hematoxylin_high","eosin_high","blur","half_resolution","jpeg50","double_field")
SEEDS=(42,43,44)

def auc(y,p):
    pos=p[y==1];neg=p[y==0]
    if not len(pos) or not len(neg):return None
    return float(((pos[:,None]>neg)+(pos[:,None]==neg)*.5).mean())

def balanced_accuracy(y,p):
    pred=p>=.5
    if not ((y==0).any() and (y==1).any()): return None
    return float(((pred[y==1]).mean()+(~pred[y==0]).mean())/2)

def summarize(rows):
    groups={}
    for enc in sorted({r["encoder"] for r in rows}):
        groups[enc]={}
        for head in ("ABMIL","CLAM-SB"):
            d=[r for r in rows if r["encoder"]==enc and r["head"]==head]
            seeds=sorted({r["seed"] for r in d})
            result={}
            for split in ("test","external_unlabelled"):
                res={}
                for c in CONDITIONS:
                    a=[r for r in d if r["split"]==split and r["condition"]==c]
                    if not a:continue
                    item={"slides":len({r["slide_id"] for r in a}),"seed_runs":len(seeds),
                          "mean_abs_score_delta":float(np.mean([r["abs_delta"] for r in a])),
                          "fraction_delta_gt_0_20":float(np.mean([r["abs_delta"]>.2 for r in a])),
                          "mean_bag_range":float(np.mean([r["bag_range"] for r in a])),
                          "mean_attention_top8_jaccard":float(np.mean([r["attention_jaccard"] for r in a])),
                          "mean_embedding_cosine":float(np.mean([r["embedding_cosine"] for r in a]))}
                    if split=="test":
                        metrics=[]
                        for seed in seeds:
                            r=[v for v in a if v["seed"]==seed]
                            y=np.array([v["label"] for v in r]);p=np.array([v["score"] for v in r])
                            metrics.append({"seed":seed,"auc":auc(y,p),"balanced_accuracy":balanced_accuracy(y,p)})
                        item["per_seed"]=metrics
                        valid=[m["auc"] for m in metrics if m["auc"] is not None]
                        item["mean_auc"]=float(np.mean(valid)) if valid else None
                        item["auc_seed_range"]=[min(valid),max(valid)] if valid else None
                        ba=[m["balanced_accuracy"] for m in metrics if m["balanced_accuracy"] is not None]
                        item["mean_balanced_accuracy"]=float(np.mean(ba)) if ba else None
                    res[c]=item
                result[split]=res
            groups[enc][head]=result
    return groups

def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,default=Path("results"));p.add_argument("--epochs",type=int,default=35);p.add_argument("--partial",action="store_true");a=p.parse_args()
    torch.set_num_threads(2)
    folders=[a.results/name for name in ("small","medium") if (a.results/name/"metadata.json").exists()]
    if not folders:raise ValueError("No encoder results")
    meta=[json.loads((folder/"metadata.json").read_text()) for folder in folders]
    common=set.intersection(*[{e["slide_id"] for e in m["completed"]} for m in meta])
    entries=[e for e in meta[0]["completed"] if e["slide_id"] in common]
    train=[e for e in entries if e["split"]=="train"]
    test=[e for e in entries if e["split"]=="test"]
    external=[e for e in entries if e["split"]=="external_unlabelled"]
    if any(e["patient"] in {x["patient"] for x in test} for e in train):
        raise ValueError("Train-test patient overlap")
    if len(train)<4 or min(sum(e["label"]==c for e in train) for c in (0,1))<2:
        raise ValueError("Need at least two training slides per class before a meaningful MIL fit")
    if not a.partial and (len(folders)!=2 or any(m["pending"] for m in meta)):
        raise ValueError("Expected both encoders and complete selected cohort")
    if min(sum(e["label"]==c for e in test) for c in (0,1))<1:raise ValueError("Need both test classes")
    all_rows=[];histories={};ckpt=a.results/"checkpoints";ckpt.mkdir(exist_ok=True)
    for folder,m in zip(folders,meta):
        encoder=folder.name
        lookup={e["slide_id"]:e for e in m["completed"]}
        data={}
        for e in entries:
            name=e["slide_id"];record=lookup[name]
            with np.load(folder/f"{name}.npz",allow_pickle=False) as f:
                # Matching spatial regions are a hard condition for representation comparisons.
                if len(f["coordinates"])!=record["configuration"]["count"]:raise ValueError("Feature/coordinate count")
                data[name]={c:torch.from_numpy(f[c].copy()) for c in record["configuration"]["conditions"]}
            if len(folders)>1:
                with np.load(folders[0]/f"{name}.npz",allow_pickle=False) as first, np.load(folder/f"{name}.npz",allow_pickle=False) as second:
                    if not np.array_equal(first["coordinates"],second["coordinates"]):raise ValueError(f"Coordinate mismatch {name}")
        bags=[data[e["slide_id"]]["baseline"] for e in train]
        labels=[e["label"] for e in train]
        for head in ("ABMIL","CLAM-SB"):
            for seed in SEEDS:
                model,history=fit(bags,labels,seed,head=="CLAM-SB",a.epochs)
                key=f"{encoder}_{head}_{seed}"
                torch.save(model.state_dict(),ckpt/f"{key}.pt")
                histories[key]=history
                for e in test+external:
                    name=e["slide_id"];base=data[name]["baseline"]
                    base_score,attention=score(model,base)
                    top=set(np.argsort(attention)[-8:].tolist())
                    slide_seed=int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],"little")
                    rng=np.random.default_rng(seed+slide_seed)
                    subsets=[rng.choice(len(base),size=len(base)//2,replace=False) for _ in range(30)]
                    for condition in CONDITIONS:
                        x=data[name][condition]
                        s,att=score(model,x)
                        ranks=set(np.argsort(att)[-8:].tolist())
                        sample_scores=[score(model,x[idx])[0] for idx in subsets]
                        cos=torch.nn.functional.cosine_similarity(base,x,dim=1).mean().item()
                        all_rows.append({"encoder":encoder,"head":head,"seed":seed,
                                         "slide_id":name,"dataset":e["dataset"],"split":e["split"],
                                         "label":e["label"],"condition":condition,"score":s,"baseline_score":base_score,
                                         "abs_delta":abs(s-base_score),"bag_range":max(sample_scores)-min(sample_scores),
                                         "attention_jaccard":len(top&ranks)/len(top|ranks),
                                         "embedding_cosine":cos})
                print("MIL",encoder,head,seed,"terminal train loss",history[-1],flush=True)
    write_csv(a.results/"mil_predictions.csv",all_rows)
    output={"scope":"Matched exploratory trained MIL heads on frozen HistoEncoder variants. Both heads use same bags and fixed seeds; test labels excluded from training.",
            "train":train,"test":test,"external_unlabelled":external,
            "pending":sorted(set.union(*[set(m["pending"]) for m in meta])),
            "encoders":{folder.name:{k:v for k,v in m.items() if k!="completed"} for folder,m in zip(folders,meta)},
            "seeds":list(SEEDS),"epochs":a.epochs,"metrics":summarize(all_rows),"training_history":histories}
    (a.results/"mil_summary.json").write_text(json.dumps(output,indent=2),encoding="utf8")

if __name__=="__main__":main()
