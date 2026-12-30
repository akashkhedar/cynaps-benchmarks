"""Deterministic, spatially aligned stress conditions for RGB H&E images."""
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.color import rgb2hed, hed2rgb

CONDITIONS = ("baseline", "hematoxylin_low", "hematoxylin_high",
              "eosin_low", "eosin_high", "blur", "half_resolution", "jpeg50")


def transform(image, condition):
    if condition == "baseline":
        return image.copy()
    if condition.startswith(("hematoxylin_", "eosin_")):
        # Preserve residual chromatic information by applying the OD difference.
        rgb = image.astype(np.float64) / 255
        stains = rgb2hed(rgb)
        changed = stains.copy()
        channel = 0 if condition.startswith("hematoxylin") else 1
        changed[..., channel] *= 0.75 if condition.endswith("low") else 1.25
        original = np.maximum(hed2rgb(stains), 1e-6)
        adjusted = rgb * hed2rgb(changed) / original
        return np.rint(np.clip(adjusted, 0, 1) * 255).astype(np.uint8)
    if condition == "blur":
        sigma = 0.8 if min(image.shape[:2]) <= 32 else 2.0
        return np.rint(gaussian_filter(image.astype(np.float32), (sigma, sigma, 0))).astype(np.uint8)
    pil = Image.fromarray(image)
    if condition == "half_resolution":
        w, h = pil.size
        return np.asarray(pil.resize((max(1, w // 2), max(1, h // 2)), Image.Resampling.BILINEAR)
                          .resize((w, h), Image.Resampling.BILINEAR))
    if condition == "jpeg50":
        stream = BytesIO()
        pil.save(stream, format="JPEG", quality=50)
        stream.seek(0)
        return np.asarray(Image.open(stream).convert("RGB"))
    raise ValueError(condition)


def classification_metrics(truth, prediction, n_classes=9):
    matrix = np.bincount(n_classes * truth + prediction, minlength=n_classes**2).reshape(n_classes, n_classes)
    tp = matrix.diagonal()
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    included = actual > 0
    recall = np.divide(tp, actual, out=np.zeros(n_classes), where=actual > 0)
    f1 = np.divide(2 * tp, actual + predicted, out=np.zeros(n_classes), where=actual + predicted > 0)
    return {"accuracy": float(tp.sum() / matrix.sum()), "macro_f1": float(f1[included].mean()),
            "balanced_accuracy": float(recall[included].mean()), "confusion_matrix": matrix.tolist(),
            "class_recall": [float(x) if present else None for x, present in zip(recall, included)]}


def segmentation_metrics(truth, prediction, ignore):
    if truth.shape != prediction.shape or truth.shape != ignore.shape:
        raise ValueError("Mask shapes differ")
    valid = ~ignore.astype(bool)
    if not valid.any():
        raise ValueError("Image has no evaluable pixels")
    a, b = truth[valid], prediction[valid]
    af, bf = a > 0, b > 0
    overlap = np.count_nonzero(af & bf)
    total = int(af.sum() + bf.sum())
    union = total - overlap
    # Relabel after excluding ambiguous pixels. IDs can be sparse.
    a_ids, ai = np.unique(a, return_inverse=True)
    b_ids, bi = np.unique(b, return_inverse=True)
    a_count = np.bincount(ai)
    b_count = np.bincount(bi)
    both = af & bf
    pairs, counts = np.unique(np.stack((ai[both], bi[both]), axis=1), axis=0, return_counts=True)
    iou = counts / (a_count[pairs[:, 0]] + b_count[pairs[:, 1]] - counts)
    matches = iou[iou > .5]
    na, nb = int((a_ids > 0).sum()), int((b_ids > 0).sum())
    denominator = (na + nb) / 2
    return {"dice": 2 * overlap / total if total else 1.0,
            "iou": overlap / union if union else 1.0,
            "instance_f1": len(matches) / denominator if denominator else 1.0,
            "panoptic_quality": float(matches.sum() / denominator) if denominator else 1.0,
            "count_error": nb - na, "truth_count": na, "prediction_count": nb}


def paired_interval(deltas, groups, seed, draws=1000):
    """Cluster bootstrap over provided groups; image bootstrap if groups are unique."""
    deltas = np.asarray(deltas)
    groups = np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=deltas)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    if len(unique) < 2:
        return [None, None]
    indices = rng.integers(len(unique), size=(draws, len(unique)))
    means = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return np.quantile(means, [.025, .975]).tolist()
