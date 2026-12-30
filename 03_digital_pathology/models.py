"""Dataset readers and explicit pretrained model adapters."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image


def stratified_indices(groups, limit, seed):
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    if not limit or limit >= len(groups):
        return np.arange(len(groups))
    buckets = [list(rng.permutation(np.flatnonzero(groups == group))) for group in np.unique(groups)]
    chosen = []
    while len(chosen) < limit:
        for bucket in buckets:
            if bucket and len(chosen) < limit:
                chosen.append(bucket.pop())
    return np.array(sorted(chosen))


def classification_cases(path, limit, seed):
    with np.load(path, allow_pickle=False) as dataset:
        images = dataset["test_images"]
        labels = dataset["test_labels"].reshape(-1)
    if images.shape != (len(labels), 28, 28, 3) or labels.min() < 0 or labels.max() >= 9:
        raise ValueError("Expected official RGB 28px PathMNIST test split")
    for index in stratified_indices(labels, limit, seed):
        yield str(index), str(index), images[index], int(labels[index]), None


def segmentation_cases(manifest, limit, seed):
    manifest = Path(manifest)
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Manifest is empty or has duplicate IDs")
    for index in stratified_indices([row["group"] for row in rows], limit, seed):
        row = rows[index]
        image = np.asarray(Image.open(manifest.parent / row["image"]).convert("RGB"))
        mask = np.asarray(Image.open(manifest.parent / row["mask"]))
        ignore = np.asarray(Image.open(manifest.parent / row["ignore"])) > 0
        if mask.ndim != 2 or mask.dtype.kind not in "ui" or mask.shape != image.shape[:2] or ignore.shape != mask.shape:
            raise ValueError(f"Invalid instance/ambiguous masks: {row['id']}")
        yield row["id"], row["group"], image, mask, ignore


def classification_model(checkpoint, device):
    import torch
    from torch import nn
    from torchvision.models import resnet18

    model = resnet18(weights=None, num_classes=9)
    model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state["net"] if "net" in state else state
    state = {k.removeprefix("module.").replace(".shortcut.", ".downsample.").replace("linear.", "fc."): v
             for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    def predict(images):
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1
        with torch.inference_mode():
            return model(x).argmax(1).cpu().numpy()

    return predict


def segmentation_model(model_directory):
    from csbdeep.utils import normalize
    from stardist.models import StarDist2D

    directory = Path(model_directory).resolve()
    for filename in ("config.json", "weights_best.h5", "thresholds.json"):
        if not (directory / filename).is_file():
            raise FileNotFoundError(directory / filename)
    model = StarDist2D(None, name=directory.name, basedir=str(directory.parent))

    def predict(images):
        return [model.predict_instances(normalize(image, 1, 99.8, axis=(0, 1)), verbose=False)[0]
                for image in images]

    return predict
