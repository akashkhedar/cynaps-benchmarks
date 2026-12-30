"""Read exact level-zero regions from pyramidal TIFF/SVS without decoding entire slides."""
from functools import lru_cache
from pathlib import Path
import math
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
import tifffile


class Slide:
    def __init__(self, path):
        self.file = tifffile.TiffFile(path)
        self.series = self.file.series[0]
        self.page = self.series.levels[0].pages[0]
        self.height, self.width = self.page.imagelength, self.page.imagewidth
        if not self.page.is_tiled or self.page.samplesperpixel != 3:
            raise ValueError("Expected tiled RGB WSI")
        self.tw, self.th = self.page.tilewidth, self.page.tilelength
        self.columns = math.ceil(self.width / self.tw)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._tile.cache_clear()
        self.file.close()

    def metadata(self):
        description = str(self.page.description)
        mpp_match = re.search(r"MPP\s*=\s*([0-9.]+)", description)
        objective = re.search(r"AppMag\s*=\s*([0-9.]+)", description)
        return {"width": self.width, "height": self.height,
                "levels": len(self.series.levels),
                "mpp": float(mpp_match[1]) if mpp_match else None,
                "objective": float(objective[1]) if objective else None}

    def thumbnail(self):
        levels = [level for level in self.series.levels if max(level.shape[:2]) <= 4096]
        if not levels:
            raise ValueError("No bounded pyramid thumbnail available")
        arr = levels[-1].asarray()
        image = Image.fromarray(arr).convert("RGB")
        image.thumbnail((1200,1200),Image.Resampling.BILINEAR)
        return np.asarray(image)

    @lru_cache(maxsize=48)
    def _tile(self, index):
        p = self.page
        n = p.databytecounts[index]
        if not n:
            return np.full((self.th, self.tw, 3), 255, np.uint8)
        self.file.filehandle.seek(p.dataoffsets[index])
        data = self.file.filehandle.read(n)
        if len(data) != n:
            raise IOError("Truncated tile")
        decoded, _, _ = p.decode(data, index, jpegtables=p.jpegtables)
        if decoded is None:
            raise IOError("TIFF tile decode failed")
        return decoded[0]

    def region(self, x, y, size):
        if not (0 <= x <= self.width-size and 0 <= y <= self.height-size):
            raise ValueError("Region outside slide bounds")
        out = np.empty((size, size, 3), np.uint8)
        for row in range(y//self.th, (y+size-1)//self.th+1):
            for col in range(x//self.tw, (x+size-1)//self.tw+1):
                tile = self._tile(row*self.columns+col)
                tx,ty=col*self.tw,row*self.th
                x0,x1=max(x,tx), min(x+size,tx+self.tw)
                y0,y1=max(y,ty), min(y+size,ty+self.th)
                out[y0-y:y1-y,x0-x:x1-x]=tile[y0-ty:y1-ty,x0-tx:x1-tx]
        return out


def tissue_fraction(rgb):
    a=rgb.astype(np.int16)
    return float(np.mean((a.max(-1)-a.min(-1)>=18) & (a.mean(-1)<230)))


def polygons(path):
    if not path:
        return []
    result=[]
    for annotation in ET.parse(path).getroot().findall(".//Annotation"):
        group=annotation.attrib.get("PartOfGroup","").lower()
        if group not in {"tumor","exclusion","_0","_1"}:
            raise ValueError(f"Unexpected CAMELYON annotation group {group}")
        coords=sorted(annotation.findall(".//Coordinate"),key=lambda c:int(c.attrib["Order"]))
        points=[(float(c.attrib["X"]),float(c.attrib["Y"])) for c in coords]
        if len(points)>=3:
            result.append((group in {"tumor","_0"},points))
    return result


def tumor_mask(items,x,y,size):
    image=Image.new("1",(size,size))
    draw=ImageDraw.Draw(image)
    for is_tumor in (True,False):
        for positive,points in items:
            if positive != is_tumor:
                continue
            xx,yy=zip(*points)
            if max(xx)<x or min(xx)>x+size or max(yy)<y or min(yy)>y+size:
                continue
            draw.polygon([(a-x,b-y) for a,b in points],fill=int(is_tumor))
    return np.asarray(image,dtype=bool)


def sample(slide, annotations, count, seed, size=224):
    thumb=slide.thumbnail()
    a=thumb.astype(np.int16)
    mask=(a.max(-1)-a.min(-1)>=18)&(a.mean(-1)<230)
    ys,xs=np.nonzero(mask)
    rng=np.random.default_rng(seed)
    candidates=rng.permutation(len(xs))
    centers=[]
    seen=set()
    for idx in candidates:
        cx=int((xs[idx]+0.5)*slide.width/thumb.shape[1])
        cy=int((ys[idx]+0.5)*slide.height/thumb.shape[0])
        x,y=(cx-size//2)//size*size,(cy-size//2)//size*size
        if (x,y) in seen or x<size//2 or y<size//2 or x+size*3//2>=slide.width or y+size*3//2>=slide.height:
            continue
        seen.add((x,y))
        im=slide.region(x,y,size)
        if tissue_fraction(im)<.55:
            continue
        centers.append((x,y,"uniform"))
        if len(centers)>=count:
            break
    # Annotation-enriched tiles are used only for local lesion metrics, never for
    # slide-level aggregation or tissue-sampling variability.
    for positive, points in annotations:
        if not positive:
            continue
        xx,yy=zip(*points)
        for _ in range(120):
            cx=rng.uniform(min(xx),max(xx)); cy=rng.uniform(min(yy),max(yy))
            x,y=int(cx-size/2),int(cy-size/2)
            if (x,y) in seen or x<size//2 or y<size//2 or x+size*3//2>=slide.width or y+size*3//2>=slide.height:
                continue
            if tumor_mask(annotations,x,y,size).mean()<.75:
                continue
            if tissue_fraction(slide.region(x,y,size))<.55:
                continue
            seen.add((x,y))
            centers.append((x,y,"lesion"))
            if sum(c[2]=="lesion" for c in centers)>=min(16,count//2):
                return centers
    return centers
