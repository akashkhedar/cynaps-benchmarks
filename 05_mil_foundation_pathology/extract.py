"""Extract paired frozen HistoEncoder embeddings from matched native slide regions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import timm
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parent
V2=next(p for p in (ROOT.parent/"pathology_v2",ROOT.parent/"04_whole_slide_pathology") if (p/"wsi.py").is_file())
sys.path.insert(0,str(V2))
from wsi import Slide,sample
from model import transform

CONDITIONS=("baseline","hematoxylin_high","eosin_high","blur","half_resolution","jpeg50","double_field")
MODELS={"small":"xcit_small_12_p16_224.histoencoder","medium":"xcit_medium_24_p16_224.histoencoder"}


def digest(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def load_encoder(path,device):
    config=json.loads((path/"config.json").read_text())
    model=timm.create_model(config["architecture"],pretrained=False,num_classes=0)
    model.load_state_dict(load_file(path/"model.safetensors"),strict=True)
    model.to(device).eval()
    mean=torch.tensor(config["pretrained_cfg"]["mean"],device=device)[None,:,None,None]
    std=torch.tensor(config["pretrained_cfg"]["std"],device=device)[None,:,None,None]
    def predict(images):
        x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).to(device=device,dtype=torch.float32)/255
        x=(x-mean)/std
        with torch.inference_mode(),torch.autocast(device_type="cuda",dtype=torch.float16,enabled=device.startswith("cuda")):
            result=model(x)
        return result.float().cpu().numpy()
    return predict,config


def positions_for(slide,entry,size,seed):
    seed=seed+int.from_bytes(hashlib.sha256(entry["slide_id"].encode()).digest()[:4],"little")
    result=sample(slide,[],size,seed)
    if len(result)!=size:
        raise ValueError(f"{entry['slide_id']} yielded {len(result)} of {size} regions")
    return [(x,y) for x,y,_ in result]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cohort",type=Path,default=Path("inputs/cohort.json"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--encoder",choices=MODELS,required=True)
    p.add_argument("--train-tiles",type=int,default=128)
    p.add_argument("--test-tiles",type=int,default=64)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="cuda")
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    entries=json.loads(args.cohort.read_text())
    path=ROOT/"inputs"/MODELS[args.encoder]
    predictor,cfg=load_encoder(path,args.device)
    model_hash=digest(path/"model.safetensors")
    args.results.mkdir(parents=True,exist_ok=True)
    folder=args.results/args.encoder;folder.mkdir(exist_ok=True)
    metadata={"model":MODELS[args.encoder],"model_sha256":model_hash,"config_sha256":digest(path/"config.json"),
              "feature_dim":cfg["num_features"],"device":args.device,"train_tiles":args.train_tiles,
              "test_tiles":args.test_tiles,"seed":args.seed,"completed":[],"pending":[]}
    for entry in entries:
        candidates=(ROOT/entry["path"],ROOT/"inputs"/"slides"/entry["filename"],V2/"inputs"/"slides"/entry["filename"])
        slide_path=next((p for p in candidates if p.is_file() and p.stat().st_size==entry["size"]),candidates[0])
        s=entry["slide_id"]
        file=folder/f"{s}.npz"
        info=folder/f"{s}.json"
        sparse=ROOT/"inputs"/"regions"/f"{s}.npz"
        sparse_meta=sparse.with_suffix(".json")
        full=slide_path.is_file() and slide_path.stat().st_size==entry["size"]
        if not full and not (sparse.exists() and sparse_meta.exists()):
            metadata["pending"].append(s)
            if not args.partial:raise FileNotFoundError(slide_path)
            continue
        count=args.train_tiles if entry["split"]=="train" else args.test_tiles
        conditions=("baseline",) if entry["split"]=="train" else CONDITIONS
        configuration={"weights":model_hash,"seed":args.seed,"count":count,"conditions":list(conditions)}
        if file.exists() and info.exists():
            record=json.loads(info.read_text())
            if record["configuration"]!=configuration:raise ValueError(f"Cached settings mismatch: {s}")
            metadata["completed"].append(record)
            print("REUSE",args.encoder,s,flush=True);continue
        if full:
            with slide_path.open("rb") as fp:
                if hashlib.file_digest(fp,"md5").hexdigest()!=entry["md5"]:raise ValueError(f"MD5 mismatch: {s}")
            with Slide(slide_path) as slide:
                coordinates=positions_for(slide,entry,count,args.seed)
                rgb=[slide.region(x,y,224) for x,y in coordinates]
                wide=[slide.region(x-112,y-112,448) for x,y in coordinates] if "double_field" in conditions else []
                provenance={**slide.metadata(),"read_method":"complete local WSI","full_md5_verified":True}
        else:
            provenance=json.loads(sparse_meta.read_text())
            if provenance["count"]!=count or provenance["seed"]!=args.seed or digest(sparse)!=provenance["region_sha256"]:
                raise ValueError(f"Sparse region provenance mismatch: {s}")
            with np.load(sparse,allow_pickle=False) as data:
                coordinates=data["coordinates"];rgb=data["images"];wide=data["wide"]
            # Per-range hashes remain in the separate region provenance record.
            provenance={k:v for k,v in provenance.items() if k!="requested_ranges"}
        features={}
        for condition in conditions:
            images=[transform(image,condition) for image in (wide if condition=="double_field" else rgb)]
            result=np.concatenate([predictor(images[i:i+args.batch]) for i in range(0,len(images),args.batch)])
            if not np.isfinite(result).all():raise ValueError(f"Nonfinite features: {s}/{condition}")
            features[condition]=result
        np.savez_compressed(file,coordinates=np.asarray(coordinates),**features)
        record={**entry,**provenance,"configuration":configuration,"feature_sha256":digest(file)}
        info.write_text(json.dumps(record,indent=2),encoding="utf8")
        metadata["completed"].append(record)
        print("DONE",args.encoder,entry["split"],s,len(coordinates),flush=True)
    (folder/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf8")

if __name__=="__main__":main()
