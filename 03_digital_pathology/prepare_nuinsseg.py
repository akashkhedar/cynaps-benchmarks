"""Extract a deterministic organ-balanced sample and create its exact manifest."""
import argparse
import csv
from pathlib import Path
import random
import zipfile
import zlib

from remote_zip import RemoteZip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--output", type=Path, default=Path("inputs/nuinsseg"))
    parser.add_argument("--per-organ", type=int, default=1, help="0 = all cases")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source = RemoteZip(args.archive) if args.archive.startswith("https://") else args.archive
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    groups = {}
    with zipfile.ZipFile(source) as archive:
        names = set(archive.namelist())
        for name in sorted(names):
            parts = name.split("/")
            if len(parts) == 3 and parts[1] == "tissue images" and name.endswith(".png"):
                group, _, filename = parts
                stem = Path(filename).stem
                groups.setdefault(group, []).append({"id": stem, "group": group, "image": name,
                    "mask": f"{group}/label masks modify/{stem}.tif",
                    "ignore": f"{group}/vague areas/mask binary/{stem}.png"})
        rng = random.Random(args.seed)
        rows = []
        for group, candidates in sorted(groups.items()):
            rows.extend(rng.sample(candidates, min(args.per_organ, len(candidates))) if args.per_organ else candidates)
        requested = {row[key] for row in rows for key in ("image", "mask", "ignore")}
        if not requested <= names or not rows:
            raise ValueError("Archive is missing expected NuInsSeg files")
        for name in sorted(requested, key=lambda path: archive.getinfo(path).header_offset):
            path = output / name
            info = archive.getinfo(name)
            if path.is_file() and path.stat().st_size == info.file_size and zlib.crc32(path.read_bytes()) == info.CRC:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
            print(name, flush=True)
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "group", "image", "mask", "ignore"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Prepared {len(rows)} cases in {len(groups)} organ groups")


if __name__ == "__main__":
    main()
