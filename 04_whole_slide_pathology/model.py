"""Frozen MONAI model and matched perturbations, with native field-of-view conditions."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.color import rgb2hed, hed2rgb
from io import BytesIO

CONDITIONS=("baseline","hematoxylin_low","hematoxylin_high","eosin_low","eosin_high","blur","half_resolution","jpeg50","double_field")

def transform(rgb, condition):
    if condition=="baseline": return rgb.copy()
    if condition.startswith(("hematoxylin","eosin")):
        a=rgb.astype(float)/255
        stains=rgb2hed(a); changed=stains.copy()
        channel=0 if condition.startswith("hematoxylin") else 1
        changed[...,channel]*=.75 if condition.endswith("low") else 1.25
        return np.rint(np.clip(a*hed2rgb(changed)/np.maximum(hed2rgb(stains),1e-6),0,1)*255).astype(np.uint8)
    if condition=="blur":
        return np.rint(gaussian_filter(rgb.astype(np.float32),(1.25,1.25,0))).astype(np.uint8)
    pil=Image.fromarray(rgb)
    if condition in {"half_resolution","double_field"}:
        if condition=="half_resolution":
            pil=pil.resize((112,112),Image.Resampling.BILINEAR)
        return np.asarray(pil.resize((224,224),Image.Resampling.BILINEAR))
    if condition=="jpeg50":
        stream=BytesIO(); pil.save(stream,format="JPEG",quality=50); stream.seek(0)
        return np.asarray(Image.open(stream).convert("RGB"))
    raise ValueError(condition)

def model(weights, device):
    import torch
    from torch import nn
    from torchvision.models import resnet18
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            backbone=resnet18(weights=None)
            self.features=nn.Sequential(*list(backbone.children())[:-2])
            self.fc=nn.Conv2d(512,1,1)
        def forward(self, x):
            feature=self.features(x).mean((2,3),keepdim=True)
            return self.fc(feature).flatten(), feature.flatten(1)
    net=Network()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    net.to(device).eval()
    def infer(images):
        x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).float().to(device)/127.5-1
        with torch.inference_mode():
            logit, features=net(x)
            return logit.sigmoid().cpu().numpy(), features.cpu().numpy()
    return infer
