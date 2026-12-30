"""Run paired, fixed-model robustness experiments and export raw evidence."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from metrics import CONDITIONS, classification_metrics, paired_interval, segmentation_metrics, transform
from models import classification_cases, classification_model, segmentation_cases, segmentation_model

CLASSES = ["adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle",
           "normal colon mucosa", "cancer-associated stroma", "adenocarcinoma epithelium"]


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            sha.update(chunk)
    return sha.hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def panel(path, image, adjusted, truth, baseline, shifted, condition, task):
    panels = [image, adjusted]
    if task == "segmentation":
        def overlay(rgb, masks):
            rgb = rgb.copy()
            for mask, color in masks:
                foreground = mask > 0
                rgb[foreground] = np.rint(.55 * rgb[foreground] + .45 * np.array(color)).astype(np.uint8)
            return rgb
        panels += [overlay(image, [(truth, (0, 220, 120))]),
                   overlay(image, [(baseline, (255, 90, 70))]),
                   overlay(adjusted, [(shifted, (255, 90, 70))])]
    labels = ["Original", condition]
    if task == "segmentation":
        labels += ["Truth", "Baseline prediction", "Shifted prediction"]
    else:
        labels = [f"Truth: {CLASSES[truth]} / predicted: {CLASSES[baseline]}",
                  f"{condition}: {CLASSES[shifted]}"]
    width = 256 if task == "segmentation" else 350
    canvas = Image.new("RGB", (width * len(panels), width + 34), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (item, label) in enumerate(zip(panels, labels)):
        canvas.paste(Image.fromarray(item).resize((width, width), Image.Resampling.NEAREST), (i * width, 0))
        draw.text((i * width + 5, width + 7), label, fill="black")
    canvas.save(path)


def run(task, cases, predict, output, seed):
    rows, worst = [], {}
    output.mkdir(parents=True, exist_ok=True)
    for i, (identifier, group, image, truth, ignore) in enumerate(cases, 1):
        images = [transform(image, condition) for condition in CONDITIONS]
        predictions = predict(images)
        if len(predictions) != len(CONDITIONS):
            raise ValueError("Model returned unexpected number of predictions")
        base = predictions[0]
        for condition, adjusted, prediction in zip(CONDITIONS, images, predictions):
            row = {"id": identifier, "group": group, "condition": condition}
            if task == "classification":
                row.update(truth=int(truth), prediction=int(prediction), correct=int(prediction == truth),
                           flipped=int(prediction != base), new_error=int(base == truth and prediction != truth))
                drop = int(base == truth) - int(prediction == truth)
            else:
                row.update(segmentation_metrics(truth, prediction, ignore))
                drop = segmentation_metrics(truth, base, ignore)["panoptic_quality"] - row["panoptic_quality"]
            rows.append(row)
            if condition != "baseline" and drop > 0:
                candidates = worst.setdefault(condition, [])
                if len(candidates) < 3 or drop > candidates[-1][0]:
                    candidates.append((drop, identifier, image.copy(), adjusted.copy(), truth, base, prediction))
                    candidates.sort(key=lambda candidate: (-candidate[0], candidate[1]))
                    del candidates[3:]
        if i % (1 if task == "segmentation" else 25) == 0:
            print(f"{task}: {i} cases", flush=True)
    if not rows:
        raise ValueError("No cases evaluated")
    write_csv(output / "cases.csv", rows)
    result = {"task": task, "sample_count": i, "metrics": {}, "failure_examples": []}
    baseline_rows = [row for row in rows if row["condition"] == "baseline"]
    groups = [row["group"] for row in baseline_rows]
    names = ("correct",) if task == "classification" else ("dice", "iou", "instance_f1", "panoptic_quality")
    for condition in CONDITIONS:
        subset = [row for row in rows if row["condition"] == condition]
        if task == "classification":
            stats = classification_metrics(np.array([r["truth"] for r in subset]), np.array([r["prediction"] for r in subset]))
            for name in ("flipped", "new_error"):
                stats[name + "_rate"] = float(np.mean([r[name] for r in subset]))
        else:
            stats = {name: float(np.mean([r[name] for r in subset])) for name in names}
            stats["mean_absolute_count_error"] = float(np.mean([abs(r["count_error"]) for r in subset]))
        for name in names:
            difference = np.array([r[name] for r in subset]) - np.array([r[name] for r in baseline_rows])
            key = "accuracy" if name == "correct" else name
            stats[key + "_delta"] = float(difference.mean())
            stats[key + "_delta_ci95"] = paired_interval(difference, groups, seed)
        result["metrics"][condition] = stats
    for condition, examples in worst.items():
        for index, (drop, identifier, image, adjusted, truth, base, prediction) in enumerate(examples, 1):
            filename = f"{condition}_{index}.png"
            panel(output / filename, image, adjusted, truth, base, prediction, condition, task)
            result["failure_examples"].append({"id": identifier, "condition": condition, "drop": float(drop), "file": filename})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["classification", "segmentation"], required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="PathMNIST NPZ or segmentation CSV")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 = full dataset; otherwise group-balanced subset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    if args.task == "classification":
        cases = classification_cases(args.dataset, args.limit, args.seed)
        prediction = classification_model(args.model, args.device)
        model_hashes = {args.model.name: digest(args.model)}
    else:
        cases = segmentation_cases(args.dataset, args.limit, args.seed)
        prediction = segmentation_model(args.model)
        model_hashes = {p.name: digest(p) for p in sorted(args.model.iterdir()) if p.is_file()}
    result = run(args.task, cases, prediction, args.output, args.seed)
    result["provenance"] = {"dataset": args.dataset.name, "dataset_sha256": digest(args.dataset),
                            "model_sha256": model_hashes, "limit": args.limit, "seed": args.seed,
                            "device": args.device, "versions": {}}
    if args.task == "segmentation":
        with args.dataset.open(newline="", encoding="utf-8-sig") as stream:
            manifest_rows = list(csv.DictReader(stream))
        with (args.output / "cases.csv").open(newline="", encoding="utf-8") as stream:
            evaluated = {row["id"] for row in csv.DictReader(stream)}
        result["provenance"]["case_files_sha256"] = {
            row["id"]: {key: digest(args.dataset.parent / row[key]) for key in ("image", "mask", "ignore")}
            for row in manifest_rows if row["id"] in evaluated
        }
    for package in ("numpy", "Pillow", "scikit-image", "scipy", "torch", "torchvision", "tensorflow", "stardist"):
        try:
            result["provenance"]["versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
