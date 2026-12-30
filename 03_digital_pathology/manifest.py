"""Create a NuInsSeg CSV from an extracted dataset, using exact file stems."""
import argparse
import csv
from pathlib import Path


def normalized(name):
    return name.lower().replace("_", " ").replace("-", " ").strip()


def make_manifest(root, output, partial=False):
    folders = {"image": {"tissue images", "raw images", "images", "raw image patches"},
               "mask": {"label masks modify", "label masks modified"},
               "ignore": {"vague masks", "ambiguous masks", "vague mask"}}
    files = {kind: {} for kind in folders}
    for path in root.rglob("*"):
        if path.suffix.lower() not in {".png", ".tif", ".tiff"}:
            continue
        if normalized(path.parent.name) == "mask binary" and normalized(path.parent.parent.name) == "vague areas":
            key = (str(path.parent.parent.parent.relative_to(root)), path.stem)
            files["ignore"][key] = path
            continue
        for kind, names in folders.items():
            if normalized(path.parent.name) in names:
                key = (str(path.parent.parent.relative_to(root)), path.stem)
                if key in files[kind]:
                    raise ValueError(f"Duplicate {kind}: {key}")
                files[kind][key] = path
    keys = set(files["image"]) & set(files["mask"]) & set(files["ignore"])
    if not keys or (not partial and any(set(paths) != keys for paths in files.values())):
        raise ValueError(f"Cannot match images, modified masks and ambiguous masks: { {k: len(v) for k, v in files.items()} }. Create manifest explicitly.")
    if partial:
        from PIL import Image
        valid = set()
        for key in keys:
            try:
                for paths in files.values():
                    with Image.open(paths[key]) as image:
                        image.verify()
                valid.add(key)
            except (OSError, ValueError) as exc:
                print(f"Skipping invalid case {key}: {exc}")
        keys = valid
    import os
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "group", "image", "mask", "ignore"])
        writer.writeheader()
        for key in sorted(keys):
            writer.writerow({"id": "/".join(key), "group": key[0],
                             **{kind: os.path.relpath(paths[key], output.parent) for kind, paths in files.items()}})
    print(f"{len(keys)} paired cases: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    make_manifest(args.root, args.output, args.partial)
