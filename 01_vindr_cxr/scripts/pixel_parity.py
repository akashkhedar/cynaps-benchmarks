"""Compare matched native-resolution and 512px PNG pixel values."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--native",type=Path,required=True)
    parser.add_argument("--mirror",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    correlations=[]
    for record in manifest["scans"]:
        filename=record["image_id"]+".png"
        with Image.open(args.native/filename) as native, Image.open(args.mirror/filename) as mirror:
            x=np.asarray(native.convert("L").resize(mirror.size,Image.Resampling.BICUBIC),dtype=float).ravel()
            y=np.asarray(mirror.convert("L"),dtype=float).ravel()
            correlations.append(float(np.corrcoef(x,y)[0,1]))
    if not correlations or not np.isfinite(correlations).all():
        raise ValueError("Pixel correlation requires nonconstant matched images")
    summary={"paired_scans":len(correlations),"resize":"Pillow bicubic","median_pixel_pearson_r":round(float(np.median(correlations)),4)}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(summary)

if __name__=="__main__":
    main()
