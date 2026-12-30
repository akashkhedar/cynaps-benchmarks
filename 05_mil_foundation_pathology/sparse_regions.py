"""Sparse, verified HTTP-range reads from public S3 WSI objects.

The whole-file published MD5 cannot be verified for a sparse read. Exact byte
ranges, ETag and extracted region SHA256 values are written for reproducibility.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import tifffile

ROOT=Path(__file__).resolve().parent
V2=next(p for p in (ROOT.parent/"pathology_v2",ROOT.parent/"04_whole_slide_pathology") if (p/"wsi.py").is_file())
sys.path.insert(0,str(V2))
from wsi import Slide,tissue_fraction


class RangeFile(io.RawIOBase):
    def __init__(self,url,size):
        self.url=url;self.size=size;self.position=0;self.block_size=262144
        self.blocks={};self.local=threading.local();self.log=[];self.etag=None
        self.lock=threading.Lock()

    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=(0,self.position,self.size)[whence]+offset
        if self.position<0:raise ValueError("negative offset")
        return self.position

    def get(self,start,length):
        end=start+length-1
        if not hasattr(self.local,"session"):
            self.local.session=requests.Session()
        for attempt in range(4):
            try:
                headers={"Range":f"bytes={start}-{end}"}
                with self.local.session.get(self.url,headers=headers,timeout=(25,60)) as response:
                    if response.status_code!=206 or response.headers.get("Content-Range")!=f"bytes {start}-{end}/{self.size}":
                        raise OSError(f"Unexpected range response {response.status_code} {response.headers.get('Content-Range')}")
                    data=response.content
                    tag=response.headers.get("ETag")
                if len(data)!=length:raise OSError("Short byte range")
                with self.lock:
                    if self.etag and self.etag!=tag:raise OSError("S3 object changed during read")
                    self.etag=tag;self.log.append((start,length,hashlib.sha256(data).hexdigest()))
                return data
            except (requests.RequestException,OSError):
                if attempt==3:raise
                time.sleep(2**attempt)

    def read(self,size=-1):
        size=self.size-self.position if size<0 else min(size,self.size-self.position)
        if size<=0:return b""
        if size>self.block_size:
            result=self.get(self.position,size);self.position+=size;return result
        chunks=[]
        while size:
            block=self.position//self.block_size*self.block_size
            if block not in self.blocks:
                self.blocks[block]=self.get(block,min(self.block_size,self.size-block))
            offset=self.position-block
            piece=self.blocks[block][offset:offset+size]
            chunks.append(piece);self.position+=len(piece);size-=len(piece)
        return b"".join(chunks)


class SparseSlide(Slide):
    def __init__(self,url,size):
        self.remote=RangeFile(url,size)
        # Tifffile can inspect an input stream without materializing the slide.
        self.file=tifffile.TiffFile(self.remote,name="slide.tif")
        self.series=self.file.series[0];self.page=self.series.levels[0].pages[0]
        self.height,self.width=self.page.imagelength,self.page.imagewidth
        self.tw,self.th=self.page.tilewidth,self.page.tilelength
        self.columns=(self.width+self.tw-1)//self.tw
        self.decoded={}

    def __exit__(self,*args):
        self.file.close()

    def _tile(self,index):
        if index not in self.decoded:
            self._fetch(index)
        return self.decoded[index]

    def _fetch(self,index):
        p=self.page;n=p.databytecounts[index]
        data=self.remote.get(p.dataoffsets[index],n) if n else None
        if data:
            decoded,_,_=p.decode(data,index,jpegtables=p.jpegtables)
            self.decoded[index]=decoded[0]
        else:
            self.decoded[index]=np.full((self.th,self.tw,3),255,np.uint8)

    def prefetch(self,coords,size,workers):
        indices=set()
        for x,y in coords:
            for row in range(y//self.th,(y+size-1)//self.th+1):
                for col in range(x//self.tw,(x+size-1)//self.tw+1):
                    indices.add(row*self.columns+col)
        # Tile decoding initializes lazy codec metadata on first use before threads share it.
        todo=sorted(indices-set(self.decoded))
        if not todo:return
        self._fetch(todo.pop(0))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(self._fetch,todo))


def acquire_regions(entry,count,seed,workers):
    url=entry["url"]
    if not url.startswith("https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/images/"):
        raise ValueError("Only official CAMELYON16 range source is supported")
    keyseed=seed+int.from_bytes(hashlib.sha256(entry["slide_id"].encode()).digest()[:4],"little")
    with SparseSlide(url,entry["size"]) as slide:
        thumb=slide.thumbnail()
        a=thumb.astype(np.int16)
        mask=(a.max(-1)-a.min(-1)>=18)&(a.mean(-1)<230)
        ys,xs=np.nonzero(mask)
        rng=np.random.default_rng(keyseed)
        locations=[];seen=set()
        for idx in rng.permutation(len(xs)):
            cx=int((xs[idx]+.5)*slide.width/thumb.shape[1]);cy=int((ys[idx]+.5)*slide.height/thumb.shape[0])
            x,y=(cx-112)//224*224,(cy-112)//224*224
            if (x,y) in seen or x<112 or y<112 or x+336>=slide.width or y+336>=slide.height:continue
            seen.add((x,y));locations.append((x,y))
            if len(locations)>=count*3:break
        positions=[];images=[];wide=[]
        for start in range(0,len(locations),32):
            batch=locations[start:start+32]
            slide.prefetch(batch,224,workers)
            for x,y in batch:
                rgb=slide.region(x,y,224)
                if tissue_fraction(rgb)<.55:continue
                positions.append((x,y));images.append(rgb)
                if len(positions)==count:break
            if len(positions)==count:break
        if len(positions)!=count:
            raise RuntimeError(f"{entry['slide_id']}: only {len(positions)} tissue regions")
        if entry["split"]!="train":
            wide_coords=[(x-112,y-112) for x,y in positions]
            slide.prefetch(wide_coords,448,workers)
            wide=[slide.region(x,y,448) for x,y in wide_coords]
        return {"coordinates":np.array(positions),"images":np.stack(images),"wide":np.stack(wide) if wide else np.empty((0,448,448,3),np.uint8)}, {
            **slide.metadata(),"read_method":"HTTP range tiles","full_md5_verified":False,"object_etag":slide.remote.etag,
            "requested_ranges":slide.remote.log,"published_md5":entry["md5"],"count":count,"seed":seed}


def main():
    p=argparse.ArgumentParser();p.add_argument("--cohort",type=Path,default=Path("inputs/cohort.json"));p.add_argument("--train-tiles",type=int,default=128);p.add_argument("--test-tiles",type=int,default=64);p.add_argument("--seed",type=int,default=42);p.add_argument("--workers",type=int,default=10);p.add_argument("--slide-workers",type=int,default=2);a=p.parse_args()
    entries=json.loads(a.cohort.read_text());out=ROOT/"inputs"/"regions";out.mkdir(exist_ok=True)
    def has_full(e):
        candidates=(ROOT/e["path"],ROOT/"inputs"/"slides"/e["filename"],V2/"inputs"/"slides"/e["filename"])
        return any(p.is_file() and p.stat().st_size==e["size"] for p in candidates)
    new=[e for e in entries if e["dataset"]=="CAMELYON16" and not has_full(e)]
    # Interleave site/class strata to make partial evidence usable if one retrieval fails.
    new.sort(key=lambda e:e["split"]!="train")
    def one(e):
        target=out/f"{e['slide_id']}.npz"; meta=target.with_suffix(".json")
        if target.exists() and meta.exists():
            record=json.loads(meta.read_text())
            count=a.train_tiles if e["split"]=="train" else a.test_tiles
            if record["count"]!=count or record["seed"]!=a.seed or record["region_sha256"]!=hashlib.sha256(target.read_bytes()).hexdigest():
                raise ValueError(f"Cached sparse region settings or content differ: {e['slide_id']}")
            print("REUSE SPARSE",e["slide_id"],flush=True);return
        count=a.train_tiles if e["split"]=="train" else a.test_tiles
        arrays,record=acquire_regions(e,count,a.seed,a.workers)
        np.savez_compressed(target,**arrays)
        record["region_sha256"]=hashlib.sha256(target.read_bytes()).hexdigest()
        meta.write_text(json.dumps(record,indent=2))
        print("SPARSE READY",e["split"],e["slide_id"],len(arrays["coordinates"]),flush=True)
    with ThreadPoolExecutor(max_workers=a.slide_workers) as ex:
        futures=[ex.submit(one,e) for e in new]
        errors=[]
        for e,f in zip(new,futures):
            try:f.result()
            except Exception as exc:
                errors.append(e["slide_id"])
                print("SPARSE ERROR",e["slide_id"],repr(exc),flush=True)
        if errors:raise RuntimeError(f"Retry incomplete sparse reads: {errors}")

if __name__=="__main__":main()
