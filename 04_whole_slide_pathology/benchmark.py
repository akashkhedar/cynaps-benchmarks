"""Matched slide-region robustness, with independently sampled tissue and lesion tiles."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from model import CONDITIONS, model, transform
from wsi import Slide, polygons, sample, tumor_mask


def digest(path):
    with open(path,"rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf8") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def dice(truth,pred):
    return 2*int((truth&pred).sum())/int(truth.sum()+pred.sum()) if (truth.sum()+pred.sum()) else 1.


def auc(y,p):
    positives=p[y==1]; negatives=p[y==0]
    if not len(positives) or not len(negatives):
        return None
    return float(np.mean((positives[:,None]>negatives)+(positives[:,None]==negatives)*.5))


def summarize(rows, seed):
    datasets={}
    for dataset in sorted(set(r["dataset"] for r in rows)):
        data=[r for r in rows if r["dataset"]==dataset]
        conditions={}
        for cond in CONDITIONS:
            current=[r for r in data if r["condition"]==cond]
            uniform=[r for r in current if r["sampling"]=="uniform"]
            slides=sorted(set(r["slide_id"] for r in uniform))
            cases=[]
            for slide in slides:
                slide_seed=int.from_bytes(hashlib.sha256(slide.encode()).digest()[:4],"little")
                rng=np.random.default_rng(seed+slide_seed)
                tile=[r for r in uniform if r["slide_id"]==slide]
                scores=np.array([r["score"] for r in tile])
                size=max(1,len(scores)//2)
                bag_scores=[np.max(rng.choice(scores,size=size,replace=False)) for _ in range(30)]
                cases.append({"slide_id":slide,"label":tile[0]["slide_label"],
                              "tile_count":len(scores),"max_score":float(scores.max()),
                              "top10_mean":float(np.sort(scores)[-max(1,int(np.ceil(.1*len(scores)))):].mean()),
                              "bag_max_range":float(max(bag_scores)-min(bag_scores)),
                              "mean_abs_score_delta":float(np.mean([r["abs_delta"] for r in tile])),
                              "fraction_delta_gt_0_20":float(np.mean([r["abs_delta"]>.2 for r in tile]))})
            report={"tiles":len(current),"uniform_tiles":len(uniform),"slides":len(slides),
                    "mean_abs_score_delta":float(np.mean([r["abs_delta"] for r in uniform])),
                    "mean_embedding_cosine":float(np.mean([r["embedding_cosine"] for r in uniform])),
                    "fraction_delta_gt_0_20":float(np.mean([r["abs_delta"]>.2 for r in uniform])),
                    "mean_bag_max_range":float(np.mean([c["bag_max_range"] for c in cases])),
                    "slide_scores":cases}
            # Out-of-domain TCGA-LUAD has no matched metastasis target labels.
            if dataset=="CAMELYON16" and cond!="double_field":
                eligible=[r for r in current if r["tile_label"] in (0,1)]
                y=np.array([r["tile_label"] for r in eligible]); p=np.array([r["score"] for r in eligible])
                pred=p>=.5
                report["labelled_tiles"]=len(y)
                report["positive_tiles"]=int(y.sum())
                report["tile_accuracy"]=float(np.mean(pred==y))
                report["tile_auc"]=auc(y,p)
                report["coarse_tumor_tile_dice"]=dice(y.astype(bool),pred)
                sy=np.array([c["label"] for c in cases]); sp=np.array([c["max_score"] for c in cases])
                report["sampled_slide_auc"]=auc(sy,sp)
            conditions[cond]=report
        datasets[dataset]=conditions
    return datasets


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,default=Path("inputs/selected.json"))
    p.add_argument("--model",type=Path,default=Path("inputs/monai_model.pt"))
    p.add_argument("--output",type=Path,default=Path("results"))
    p.add_argument("--tiles",type=int,default=64)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="cuda")
    p.add_argument("--allow-partial",action="store_true")
    args=p.parse_args()
    entries=json.loads(args.manifest.read_text())
    infer=model(args.model,args.device)
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]; provenance=[]; failures=[]; pending=[]
    for i,entry in enumerate(entries):
        slide_path=args.manifest.parent/"slides"/entry["filename"]
        xml=slide_path.with_suffix(".xml") if entry["annotation"] else None
        if not slide_path.is_file() or slide_path.stat().st_size!=entry["size"] or (xml and not xml.is_file()):
            pending.append(entry["slide_id"])
            if not args.allow_partial: raise FileNotFoundError(slide_path)
            continue
        slide_dir=args.output/entry["slide_id"]
        slide_dir.mkdir(exist_ok=True)
        result_path=slide_dir/"paired.json"
        if result_path.exists():
            saved=json.loads(result_path.read_text())
            if saved.get("configuration") != {"tiles":args.tiles,"seed":args.seed,"weights":digest(args.model)}:
                raise ValueError(f"Cached configuration differs: {slide_dir}; use a new output directory")
            rows.extend(saved["rows"]); provenance.append({**saved["provenance"],**entry}); failures.extend(saved["failures"])
            print("REUSE",entry["slide_id"],flush=True); continue
        with Slide(slide_path) as slide:
            annotations=polygons(xml)
            positions=sample(slide,annotations,args.tiles,args.seed+i)
            if not positions:
                raise ValueError(f"No tissue tiles: {entry['slide_id']}")
            slide_rows=[]; examples=[]
            for n,(x,y,sampling) in enumerate(positions):
                rgb=slide.region(x,y,224)
                field=slide.region(x-112,y-112,448)
                images=[transform(field if cond=="double_field" else rgb,cond) for cond in CONDITIONS]
                scores,features=infer(images)
                fraction=float(tumor_mask(annotations,x,y,224).mean()) if entry["dataset"]=="CAMELYON16" else None
                truth=0 if fraction==0 else 1 if fraction is not None and fraction>=.5 else None
                if sampling=="uniform" and n<8:
                    # Save native 224px patches for independent nuclei consistency run.
                    Image.fromarray(rgb).save(slide_dir/f"native_{n}.png")
                baseline_score=float(scores[0]); baseline_feature=features[0]
                base_norm=np.linalg.norm(baseline_feature)
                for j,(condition,score,feat) in enumerate(zip(CONDITIONS,scores,features)):
                    abs_delta=abs(float(score)-baseline_score)
                    cosine=float(np.dot(feat,baseline_feature)/max(float(np.linalg.norm(feat)*base_norm),1e-12))
                    slide_rows.append({"dataset":entry["dataset"],"slide_id":entry["slide_id"],"patient":entry["patient"],
                        "center":entry["center"],"slide_label":entry["label"],"x":x,"y":y,"sampling":sampling,
                        "condition":condition,"tumor_fraction":fraction if condition!="double_field" else None,
                        "tile_label":truth if condition!="double_field" else None,"score":float(score),
                        "baseline_score":baseline_score,"abs_delta":abs_delta,"embedding_cosine":cosine})
                    if condition!="baseline":
                        examples.append((abs_delta,n,condition,rgb,images[j],baseline_score,float(score)))
            local_fail=[]
            for index,(delta,n,cond,base,shifted,bscore,sscore) in enumerate(sorted(examples,key=lambda e:-e[0])[:3],1):
                canvas=Image.new("RGB",(448,250),"white")
                canvas.paste(Image.fromarray(base),(0,0)); canvas.paste(Image.fromarray(shifted),(224,0))
                draw=ImageDraw.Draw(canvas); draw.text((5,228),f"Baseline {bscore:.3f}",fill="black"); draw.text((229,228),f"{cond} {sscore:.3f}",fill="black")
                panel=slide_dir/f"failure_{index}.png"; canvas.save(panel)
                local_fail.append({"slide_id":entry["slide_id"],"condition":cond,"delta":delta,"file":str(panel.relative_to(args.output))})
            local_prov={**entry,**slide.metadata(),"sha256":digest(slide_path),"tiles":len(positions),"annotation_sha256":digest(xml) if xml else None}
            result_path.write_text(json.dumps({"rows":slide_rows,"provenance":local_prov,"failures":local_fail,"configuration":{"tiles":args.tiles,"seed":args.seed,"weights":digest(args.model)}}),encoding="utf8")
            rows.extend(slide_rows); provenance.append(local_prov); failures.extend(local_fail)
            print("DONE",entry["slide_id"],len(positions),flush=True)
    if not rows: raise RuntimeError("No slides evaluated")
    write_csv(args.output/"tiles.csv",rows)
    (args.output/"summary.json").write_text(json.dumps({"model":"MONAI/pathology_tumor_detection","weights_sha256":digest(args.model),
        "seed":args.seed,"requested_tiles_per_slide":args.tiles,"slides":provenance,"pending":pending,
        "runtime":{p:importlib.metadata.version(p) for p in ("numpy","Pillow","tifffile","imagecodecs","torch","torchvision","scipy","scikit-image")},
        "datasets":summarize(rows,args.seed),"failure_examples":failures},indent=2),encoding="utf8")
if __name__=="__main__": main()
