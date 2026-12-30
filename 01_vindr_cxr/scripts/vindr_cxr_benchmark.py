#!/usr/bin/env python3
"""
VinDr-CXR Retrospective Multi-Reader Validation Benchmark for Cynaps.

Standalone analysis commands:
  1. analyze  - Compute full-population Fleiss' kappa & per-class split rates from annotations_train.csv
  2. curate   - Build a stratified N-scan subset (e.g. 50 dry run or 500-1,000 study) with exact % bbox conversion
  3. predict  - (Optional) Run open-source TorchXRayVision DenseNet-121 predictions on the curated images
  4. Analyze the saved predictions with analyze_15k.py.

Important integrity rule:
  All analyses of VinDr-CXR must clearly state they are retrospective analyses of
  existing anonymized radiologist labels from Nguyen et al. (2022), NOT newly recruited readers.

Citation:
  Nguyen, H. Q., et al. (2022). VinDr-CXR: An open dataset of chest X-rays with
  radiologist's annotations. Scientific Data, 9(1), 429.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Official PhysioNet VinDr-CXR 22 local abnormality classes + No finding
VINDR_LOCAL_CLASSES: List[str] = [
    "Aortic enlargement",
    "Atelectasis",
    "Calcification",
    "Cardiomegaly",
    "Clavicle fracture",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Enlarged PA",
    "ILD",
    "Infiltration",
    "Lung Opacity",
    "Lung cavity",
    "Lung cyst",
    "Mediastinal shift",
    "Nodule/Mass",
    "Other lesion",
    "Pleural effusion",
    "Pleural thickening",
    "Pneumothorax",
    "Pulmonary fibrosis",
    "Rib fracture",
]

VINDR_ALL_CLASSES: List[str] = VINDR_LOCAL_CLASSES + ["No finding"]

# Distinct hex palette for Label Studio / Cynaps RectangleLabels
LABEL_COLORS: Dict[str, str] = {
    "Aortic enlargement": "#f97316",
    "Atelectasis": "#06b6d4",
    "Calcification": "#a855f7",
    "Cardiomegaly": "#ef4444",
    "Clavicle fracture": "#f43f5e",
    "Consolidation": "#eab308",
    "Edema": "#0ea5e9",
    "Emphysema": "#84cc16",
    "Enlarged PA": "#fb923c",
    "ILD": "#14b8a6",
    "Infiltration": "#f59e0b",
    "Lung Opacity": "#ec4899",
    "Lung cavity": "#d946ef",
    "Lung cyst": "#8b5cf6",
    "Mediastinal shift": "#facc15",
    "Nodule/Mass": "#dc2626",
    "Other lesion": "#64748b",
    "Pleural effusion": "#3b82f6",
    "Pleural thickening": "#6366f1",
    "Pneumothorax": "#e11d48",
    "Pulmonary fibrosis": "#10b981",
    "Rib fracture": "#fb7185",
}

# Mapping from VinDr-CXR classes to TorchXRayVision default model pathology names
VINDR_TO_XRV: Dict[str, List[str]] = {
    "Atelectasis": ["Atelectasis"],
    "Cardiomegaly": ["Cardiomegaly"],
    "Consolidation": ["Consolidation"],
    "Edema": ["Edema"],
    "Emphysema": ["Emphysema"],
    "Infiltration": ["Infiltration"],
    "Lung Opacity": ["Lung Opacity"],
    "Nodule/Mass": ["Nodule", "Mass"],
    "Pleural effusion": ["Effusion"],
    "Pleural thickening": ["Pleural_Thickening"],
    "Pneumothorax": ["Pneumothorax"],
    "Pulmonary fibrosis": ["Fibrosis"],
}


def build_label_config(modality: str = "image") -> str:
    """Build Cynaps label config combining bbox localization + multi-label choices."""
    rect_labels = "\n".join(
        f'    <Label value="{cls}" background="{LABEL_COLORS.get(cls, "#94a3b8")}" />'
        for cls in VINDR_LOCAL_CLASSES
    )
    choices = "\n".join(
        f'    <Choice value="{cls}" />'
        for cls in VINDR_ALL_CLASSES
    )
    if modality == "dicom":
        media_tag = '  <Dicom name="image" value="$image" zoom="true" pan="true" />'
    else:
        media_tag = '  <Image name="image" value="$image" zoom="true" zoomControl="true" />'
    return (
        "<View>\n"
        '  <Header value="VinDr-CXR Retrospective Multi-Reader Validation" />\n'
        f"{media_tag}\n"
        '  <RectangleLabels name="bbox" toName="image">\n'
        f"{rect_labels}\n"
        "  </RectangleLabels>\n"
        '  <Choices name="findings" toName="image" choice="multiple">\n'
        f"{choices}\n"
        "  </Choices>\n"
        "</View>"
    )


def interpret_kappa(kappa: Optional[float]) -> str:
    """Landis & Koch (1977) qualitative interpretation."""
    if kappa is None:
        return "Insufficient Variance"
    if kappa < 0.0:
        return "Poor Agreement"
    if kappa <= 0.20:
        return "Slight Agreement"
    if kappa <= 0.40:
        return "Fair Agreement"
    if kappa <= 0.60:
        return "Moderate Agreement"
    if kappa <= 0.80:
        return "Substantial Agreement"
    return "Almost Perfect Agreement"


def compute_fleiss_kappa(count_matrix: Sequence[Sequence[int]]) -> Dict[str, Any]:
    """Standalone textbook Fleiss' kappa (matches backend validation_metrics.py)."""
    if not count_matrix:
        return {
            "kappa": None,
            "observed_agreement": None,
            "chance_agreement": None,
            "se_null": None,
            "z_score": None,
            "p_value": None,
            "interpretation": "No Multi-Rated Data",
            "num_items": 0,
            "raters_per_item": 0,
        }

    row_sums = [sum(row) for row in count_matrix]
    valid_sums = [s for s in row_sums if s >= 2]
    if not valid_sums:
        return {
            "kappa": None,
            "observed_agreement": None,
            "chance_agreement": None,
            "se_null": None,
            "z_score": None,
            "p_value": None,
            "interpretation": "Need >=2 Reads per Task",
            "num_items": 0,
            "raters_per_item": 0,
        }

    target_n = Counter(valid_sums).most_common(1)[0][0]
    filtered = [row for row, s in zip(count_matrix, row_sums) if s == target_n]
    N = len(filtered)
    k = len(filtered[0])
    n = target_n

    col_sums = [0] * k
    p_i_sum = 0.0
    denom_i = n * (n - 1)
    for row in filtered:
        sq = 0
        for j, count in enumerate(row):
            col_sums[j] += count
            sq += count * count
        p_i_sum += (sq - n) / denom_i

    p_bar = p_i_sum / N
    total_ratings = N * n
    p_j = [c / total_ratings for c in col_sums]
    p_e = sum(p * p for p in p_j)
    sum_p_cubed = sum(p * p * p for p in p_j)

    one_minus_pe = 1.0 - p_e
    if math.isclose(one_minus_pe, 0.0, abs_tol=1e-12):
        kappa: Optional[float] = 1.0 if math.isclose(p_bar, 1.0, abs_tol=1e-12) else None
        se_null = z_score = p_value = None
    else:
        kappa = (p_bar - p_e) / one_minus_pe
        var_num = max(p_e - (2 * n - 3) * (p_e ** 2) + 2 * (n - 2) * sum_p_cubed, 0.0)
        var_kappa_0 = (2.0 / (N * n * (n - 1))) * (var_num / (one_minus_pe ** 2))
        se_null = math.sqrt(var_kappa_0) if var_kappa_0 > 0 else 0.0
        if se_null > 0:
            z_score = kappa / se_null
            p_value = math.erfc(abs(z_score) / math.sqrt(2.0))
        else:
            z_score = p_value = None

    return {
        "kappa": round(kappa, 4) if kappa is not None else None,
        "observed_agreement": round(p_bar, 4),
        "chance_agreement": round(p_e, 4),
        "se_null": round(se_null, 5) if se_null is not None else None,
        "z_score": round(z_score, 3) if z_score is not None else None,
        "p_value": float(f"{p_value:.3e}") if p_value is not None else None,
        "interpretation": interpret_kappa(kappa),
        "num_items": N,
        "raters_per_item": n,
    }


def parse_vindr_csv(csv_path: Path) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], Dict[str, Any]]:
    """
    Parse VinDr-CXR annotations_train.csv into:
      scans[image_id][rad_id] = {
          "labels": sorted list of class names,
          "boxes": [{"class_name", "x_min", "y_min", "x_max", "y_max"}, ...]
      }
    """
    scans: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    required_cols = {"image_id", "class_name", "rad_id", "x_min", "y_min", "x_max", "y_max"}
    row_count = 0
    all_rad_ids: set[str] = set()
    class_row_counts: Counter = Counter()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV: {csv_path}")
        missing = required_cols - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing required VinDr-CXR columns: {sorted(missing)}")

        for row in reader:
            row_count += 1
            img_id = (row["image_id"] or "").strip()
            rad_id = (row["rad_id"] or "").strip()
            cls_name = (row["class_name"] or "").strip()
            if not img_id or not rad_id or not cls_name:
                continue

            all_rad_ids.add(rad_id)
            class_row_counts[cls_name] += 1

            entry = scans[img_id].setdefault(rad_id, {"labels_set": set(), "boxes": []})
            entry["labels_set"].add(cls_name)

            if cls_name != "No finding":
                try:
                    x_min = float(row["x_min"])
                    y_min = float(row["y_min"])
                    x_max = float(row["x_max"])
                    y_max = float(row["y_max"])
                    if x_max > x_min and y_max > y_min:
                        entry["boxes"].append(
                            {
                                "class_name": cls_name,
                                "x_min": x_min,
                                "y_min": y_min,
                                "x_max": x_max,
                                "y_max": y_max,
                            }
                        )
                except (TypeError, ValueError):
                    pass

    # Normalize label sets; if a reader marked both a finding and "No finding", drop "No finding"
    clean_scans: Dict[str, Dict[str, Dict[str, Any]]] = {}
    rater_count_dist: Counter = Counter()
    for img_id, rad_map in scans.items():
        clean_rad_map: Dict[str, Dict[str, Any]] = {}
        for rad_id, payload in rad_map.items():
            labels_set = payload["labels_set"]
            if len(labels_set) > 1 and "No finding" in labels_set:
                labels_set.discard("No finding")
            sorted_labels = sorted(labels_set) if labels_set else ["No finding"]
            clean_rad_map[rad_id] = {
                "labels": sorted_labels,
                "signature": " + ".join(sorted_labels),
                "boxes": payload["boxes"],
            }
        rater_count_dist[len(clean_rad_map)] += 1
        clean_scans[img_id] = clean_rad_map

    meta = {
        "csv_rows": row_count,
        "total_images": len(clean_scans),
        "distinct_rad_ids": sorted(all_rad_ids),
        "num_distinct_rad_ids": len(all_rad_ids),
        "rater_count_distribution": {str(k): v for k, v in sorted(rater_count_dist.items())},
        "class_row_counts": dict(class_row_counts.most_common()),
    }
    return clean_scans, meta


def classify_scan_stratum(rad_map: Dict[str, Dict[str, Any]]) -> str:
    """Classify a 3-reader scan into unanimous_normal, unanimous_pathology, or disagreement."""
    sigs = [r["signature"] for r in rad_map.values()]
    if len(set(sigs)) == 1:
        return "unanimous_normal" if sigs[0] == "No finding" else "unanimous_pathology"
    return "disagreement"


def compute_dataset_stats(
    scans: Dict[str, Dict[str, Dict[str, Any]]],
    require_raters: int = 3,
) -> Dict[str, Any]:
    """Compute exact Fleiss' kappa (exact signature + per-class binary) and split stats."""
    eligible = {
        img_id: rad_map
        for img_id, rad_map in scans.items()
        if len(rad_map) == require_raters
    }
    if not eligible:
        raise ValueError(f"No scans found with exactly {require_raters} distinct readers.")

    strata: Counter = Counter()
    all_sigs: set[str] = set()
    all_labels: set[str] = set()
    items: List[Tuple[str, List[str], List[set[str]]]] = []
    normal_vs_abnormal_splits = 0

    for img_id, rad_map in sorted(eligible.items()):
        strata[classify_scan_stratum(rad_map)] += 1
        sigs = [r["signature"] for r in rad_map.values()]
        label_sets = [set(r["labels"]) for r in rad_map.values()]
        all_sigs.update(sigs)
        for ls in label_sets:
            all_labels.update(ls)
        items.append((img_id, sigs, label_sets))

        normal_votes = sum(1 for ls in label_sets if ls == {"No finding"})
        if 0 < normal_votes < require_raters:
            normal_vs_abnormal_splits += 1

    sig_list = sorted(all_sigs)
    sig_idx = {s: i for i, s in enumerate(sig_list)}
    sig_matrix = []
    for _, sigs, _ in items:
        row = [0] * len(sig_list)
        for s in sigs:
            row[sig_idx[s]] += 1
        sig_matrix.append(row)

    overall_kappa = compute_fleiss_kappa(sig_matrix)

    per_class = []
    valid_class_kappas = []
    for cls_label in sorted(all_labels):
        binary_matrix = []
        pos_votes = 0
        total_votes = 0
        split_tasks = 0
        for _, _, label_sets in items:
            present = sum(1 for ls in label_sets if cls_label in ls)
            absent = len(label_sets) - present
            binary_matrix.append([absent, present])
            pos_votes += present
            total_votes += len(label_sets)
            if 0 < present < len(label_sets):
                split_tasks += 1
        stats = compute_fleiss_kappa(binary_matrix)
        if stats["kappa"] is not None:
            valid_class_kappas.append(stats["kappa"])
        per_class.append(
            {
                "label": cls_label,
                "positive_rate": round(pos_votes / total_votes, 4) if total_votes else 0.0,
                "positive_votes": pos_votes,
                "split_tasks": split_tasks,
                "fleiss_kappa": stats["kappa"],
                "observed_agreement": stats["observed_agreement"],
                "chance_agreement": stats["chance_agreement"],
                "interpretation": stats["interpretation"],
            }
        )

    per_class.sort(
        key=lambda c: (c["fleiss_kappa"] is None, c["fleiss_kappa"] if c["fleiss_kappa"] is not None else 999)
    )
    macro_kappa = (
        round(sum(valid_class_kappas) / len(valid_class_kappas), 4)
        if valid_class_kappas
        else None
    )

    total_eligible = len(eligible)
    disagreement_count = strata["disagreement"]

    return {
        "eligible_scans": total_eligible,
        "require_raters": require_raters,
        "strata": {
            "unanimous_normal": strata["unanimous_normal"],
            "unanimous_pathology": strata["unanimous_pathology"],
            "disagreement": disagreement_count,
        },
        "disagreement_rate_pct": round((disagreement_count / total_eligible) * 100.0, 2),
        "normal_vs_abnormal_splits": normal_vs_abnormal_splits,
        "normal_vs_abnormal_split_pct": round((normal_vs_abnormal_splits / total_eligible) * 100.0, 2),
        "overall_fleiss_kappa": overall_kappa,
        "macro_class_kappa": macro_kappa,
        "per_class": per_class,
    }


def _read_image_size(path: Path) -> Tuple[int, int]:
    """Read (width, height) from a PNG/JPG or DICOM file."""
    suffix = path.suffix.lower()
    if suffix in {".dcm", ".dicom"}:
        import pydicom

        ds = pydicom.dcmread(str(path), stop_before_pixels=True)
        return int(ds.Columns), int(ds.Rows)

    from PIL import Image

    with Image.open(path) as img:
        return int(img.width), int(img.height)


def _convert_dicom_to_png(dcm_path: Path, png_path: Path) -> Tuple[int, int]:
    """Convert a single chest X-ray DICOM (handling MONOCHROME1 inversion + windowing) to 8-bit PNG."""
    import numpy as np
    import pydicom
    from PIL import Image

    ds = pydicom.dcmread(str(dcm_path))
    arr = ds.pixel_array.astype(np.float32)

    if hasattr(ds, "RescaleSlope") and hasattr(ds, "RescaleIntercept"):
        arr = arr * float(ds.RescaleSlope) + float(ds.RescaleIntercept)

    photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    if photometric == "MONOCHROME1":
        arr = arr.max() - arr

    p_low, p_high = np.percentile(arr, [0.5, 99.5])
    if p_high > p_low:
        arr = np.clip((arr - p_low) / (p_high - p_low), 0.0, 1.0)
    else:
        arr = np.zeros_like(arr)

    img = Image.fromarray((arr * 255.0).astype(np.uint8))
    png_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(png_path)
    return int(img.width), int(img.height)


def _to_cynaps_result(
    read_payload: Dict[str, Any],
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    """Convert one radiologist's boxes + labels into Cynaps/Label Studio JSON result format."""
    result: List[Dict[str, Any]] = []

    for idx, box in enumerate(read_payload["boxes"]):
        x_pct = max(0.0, min(100.0, (box["x_min"] / width) * 100.0))
        y_pct = max(0.0, min(100.0, (box["y_min"] / height) * 100.0))
        w_pct = max(0.0, min(100.0 - x_pct, ((box["x_max"] - box["x_min"]) / width) * 100.0))
        h_pct = max(0.0, min(100.0 - y_pct, ((box["y_max"] - box["y_min"]) / height) * 100.0))
        if w_pct <= 0 or h_pct <= 0:
            continue
        result.append(
            {
                "id": f"bbox-{idx}",
                "type": "rectanglelabels",
                "from_name": "bbox",
                "to_name": "image",
                "original_width": width,
                "original_height": height,
                "image_rotation": 0,
                "value": {
                    "x": round(x_pct, 4),
                    "y": round(y_pct, 4),
                    "width": round(w_pct, 4),
                    "height": round(h_pct, 4),
                    "rotation": 0,
                    "rectanglelabels": [box["class_name"]],
                },
            }
        )

    result.append(
        {
            "id": "findings-0",
            "type": "choices",
            "from_name": "findings",
            "to_name": "image",
            "value": {
                "choices": read_payload["labels"],
            },
        }
    )
    return result


def compute_sha256_manifest(manifest_without_seal: Dict[str, Any]) -> str:
    canonical = json.dumps(
        manifest_without_seal,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


# =============================================================================
# Subcommands
# =============================================================================


def _locate_downloaded_dicom(out_dir: Path, image_id: str) -> Optional[Path]:
    """Find <image_id>.dicom under out_dir regardless of physionet CLI nesting."""
    direct = out_dir / f"{image_id}.dicom"
    if direct.exists():
        return direct
    for candidate in out_dir.rglob(f"{image_id}.dicom"):
        return candidate
    return None


def cmd_download_physionet(args: argparse.Namespace) -> None:
    """Download only the curated image_id .dicom files from PhysioNet VinDr-CXR 1.0.0."""
    import getpass
    import shutil
    import subprocess
    import httpx

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_dir = Path(args.png_out_dir) if args.convert_dicom else None

    downloaded = 0
    skipped = 0

    if args.use_cli:
        cli_bin = args.physionet_bin or shutil.which("physionet") or str(Path(sys.executable).parent / "physionet.exe")
        if not Path(cli_bin).exists() and shutil.which(cli_bin) is None:
            raise SystemExit(f"Could not find physionet CLI at {cli_bin}. Install with: python -m pip install -U physionet")

        missing_ids = [
            scan["image_id"]
            for scan in manifest["scans"]
            if _locate_downloaded_dicom(out_dir, scan["image_id"]) is None
        ]
        skipped = len(manifest["scans"]) - len(missing_ids)
        if missing_ids:
            cmd = [
                cli_bin,
                "download",
                "vindr-cxr",
                "--version",
                args.version,
                "--output",
                str(out_dir),
                "--source",
                args.source,
                "-j",
                str(max(1, min(8, args.jobs))),
            ]
            for img_id in missing_ids:
                cmd.extend(["--include", f"train/{img_id}.dicom"])
            if args.dry_run:
                cmd.append("--dry-run")
            print(f"Running official physionet CLI for {len(missing_ids)} DICOM file(s)...")
            subprocess.run(cmd, check=True)
            if args.dry_run:
                return
            downloaded = len(missing_ids)
    else:
        user = args.username or os.getenv("PHYSIONET_USERNAME") or os.getenv("PHYSIONET_USER") or input("PhysioNet username: ").strip()
        password = args.password or os.getenv("PHYSIONET_PASSWORD") or os.getenv("PHYSIONET_PASS") or getpass.getpass("PhysioNet password: ")
        if not user or not password:
            raise SystemExit("PhysioNet credentials are required (pass --username/--password or env vars).")

        base_url = f"https://physionet.org/files/vindr-cxr/{args.version}/train"
        with httpx.Client(auth=(user, password), follow_redirects=True, timeout=120.0) as client:
            for idx, scan in enumerate(manifest["scans"], 1):
                img_id = scan["image_id"]
                dcm_path = _locate_downloaded_dicom(out_dir, img_id) or (out_dir / f"{img_id}.dicom")
                if dcm_path.exists() and dcm_path.stat().st_size > 0:
                    skipped += 1
                else:
                    url = f"{base_url}/{img_id}.dicom"
                    resp = client.get(url)
                    if resp.status_code in (401, 403):
                        raise SystemExit(
                            f"PhysioNet returned HTTP {resp.status_code} for {url}. "
                            "Tip: try --use-cli after running `physionet login`."
                        )
                    resp.raise_for_status()
                    dcm_path.write_bytes(resp.content)
                    downloaded += 1
                    print(f"[{idx}/{len(manifest['scans'])}] Downloaded {img_id}.dicom ({len(resp.content)/1e6:.1f} MB)")

    failed_conversions: List[str] = []
    for scan in manifest["scans"]:
        img_id = scan["image_id"]
        dcm_path = _locate_downloaded_dicom(out_dir, img_id)
        if dcm_path is None:
            print(f"[WARN] Missing downloaded file for {img_id}")
            continue

        if args.convert_dicom and png_dir is not None:
            png_path = png_dir / f"{img_id}.png"
            try:
                if not png_path.exists():
                    w, h = _convert_dicom_to_png(dcm_path, png_path)
                else:
                    w, h = _read_image_size(png_path)
                scan["width"] = w
                scan["height"] = h
                scan["file_name"] = png_path.name
            except Exception as exc:
                failed_conversions.append(f"{img_id}: {exc}")
                w, h = _read_image_size(dcm_path)
                scan["width"] = w
                scan["height"] = h
                scan["file_name"] = dcm_path.name
        else:
            w, h = _read_image_size(dcm_path)
            scan["width"] = w
            scan["height"] = h
            scan["file_name"] = dcm_path.name

        for r in scan["reads"]:
            r_payload = {"labels": r["labels"], "boxes": r["boxes_px"]}
            r["cynaps_result"] = _to_cynaps_result(r_payload, scan["width"], scan["height"])

    if args.update_manifest:
        manifest["default_dims_used_when_images_absent"] = None
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Updated {manifest_path} with exact real pixel dimensions and bboxes.")

    if failed_conversions:
        print(f"\n[WARN] {len(failed_conversions)} DICOM->PNG conversion(s) failed (often JPEG2000 transfer syntax).")
        print("Install decoders with: python -m pip install pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg")
        for msg in failed_conversions[:5]:
            print(f"  - {msg}")

    print(f"Done. Downloaded={downloaded}, Skipped(existing)={skipped}, Output={out_dir}")


def cmd_analyze(args: argparse.Namespace) -> None:
    csv_path = Path(args.csv)
    scans, meta = parse_vindr_csv(csv_path)
    stats = compute_dataset_stats(scans, require_raters=args.require_raters)

    output = {
        "source": "VinDr-CXR (annotations_train.csv — Nguyen et al., Scientific Data 2022)",
        "retrospective_disclaimer": (
            "Retrospective analysis of existing anonymized radiologist annotations from "
            "the public VinDr-CXR dataset. Cynaps did not recruit these radiologists."
        ),
        "meta": meta,
        "population_stats": stats,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    ok = stats["overall_fleiss_kappa"]
    print(f"Analyzed {meta['csv_rows']} rows across {meta['total_images']} images ({meta['num_distinct_rad_ids']} distinct rad_ids).")
    print(f"Eligible ({args.require_raters}-reader): {stats['eligible_scans']}")
    print(f"  Unanimous normal:    {stats['strata']['unanimous_normal']}")
    print(f"  Unanimous pathology: {stats['strata']['unanimous_pathology']}")
    print(f"  Disagreement (split):{stats['strata']['disagreement']} ({stats['disagreement_rate_pct']}%)")
    print(f"  Normal vs abnormal splits: {stats['normal_vs_abnormal_splits']} ({stats['normal_vs_abnormal_split_pct']}%)")
    print(f"Overall Fleiss' kappa (exact signature): {ok['kappa']} ({ok['interpretation']})")
    print(f"Macro per-class binary Fleiss' kappa:    {stats['macro_class_kappa']}")
    print("\nLowest-agreement classes:")
    for c in stats["per_class"][:6]:
        print(f"  - {c['label']:20s} kappa={str(c['fleiss_kappa']):>7s} prev={c['positive_rate']*100:5.2f}% splits={c['split_tasks']}")
    print(f"\nSaved full stats to {out_path}")


def cmd_curate(args: argparse.Namespace) -> None:
    csv_path = Path(args.csv)
    scans, meta = parse_vindr_csv(csv_path)
    pop_stats = compute_dataset_stats(scans, require_raters=args.require_raters)

    eligible = {
        img_id: rad_map
        for img_id, rad_map in scans.items()
        if len(rad_map) == args.require_raters
    }

    images_dir = Path(args.images_dir) if args.images_dir else None
    png_out_dir = Path(args.png_out_dir) if args.png_out_dir else None

    if images_dir and not args.include_missing_images:
        available = {}
        for img_id, rad_map in eligible.items():
            for ext in (".png", ".jpg", ".jpeg", ".dicom", ".dcm"):
                if (images_dir / f"{img_id}{ext}").exists():
                    available[img_id] = rad_map
                    break
        print(f"Filtered to {len(available)} eligible scans present in {images_dir}")
        eligible = available

    buckets: Dict[str, List[str]] = {
        "unanimous_normal": [],
        "unanimous_pathology": [],
        "disagreement": [],
    }
    for img_id, rad_map in sorted(eligible.items()):
        buckets[classify_scan_stratum(rad_map)].append(img_id)

    rng = random.Random(args.seed)
    for b in buckets.values():
        rng.shuffle(b)

    target = min(args.count, len(eligible))
    if args.natural_distribution:
        # Proportional stratified sample matching full population rates
        total_e = len(eligible)
        quotas = {
            name: round((len(ids) / total_e) * target)
            for name, ids in buckets.items()
        }
    else:
        # Default balanced showcase: 40% unanimous normal, 30% unanimous pathology, 30% disagreement
        quotas = {
            "unanimous_normal": round(target * args.normal_ratio),
            "unanimous_pathology": round(target * args.pathology_ratio),
            "disagreement": target - round(target * args.normal_ratio) - round(target * args.pathology_ratio),
        }

    selected_ids: List[str] = []
    for name in ("disagreement", "unanimous_pathology", "unanimous_normal"):
        take = min(quotas[name], len(buckets[name]))
        selected_ids.extend(buckets[name][:take])

    # Top up from remaining scans if a bucket ran short
    if len(selected_ids) < target:
        used = set(selected_ids)
        leftovers = [i for ids in buckets.values() for i in ids if i not in used]
        rng.shuffle(leftovers)
        selected_ids.extend(leftovers[: target - len(selected_ids)])

    selected_ids.sort()
    selected_scans_raw = {i: eligible[i] for i in selected_ids}
    sample_stats = compute_dataset_stats(selected_scans_raw, require_raters=args.require_raters)

    records = []
    for img_id in selected_ids:
        rad_map = eligible[img_id]
        width, height = args.default_width, args.default_height
        file_name = f"{img_id}.png"

        if images_dir:
            found_path: Optional[Path] = None
            for ext in (".png", ".jpg", ".jpeg", ".dicom", ".dcm"):
                candidate = images_dir / f"{img_id}{ext}"
                if candidate.exists():
                    found_path = candidate
                    break
            if found_path:
                if args.convert_dicom and found_path.suffix.lower() in {".dicom", ".dcm"} and png_out_dir:
                    target_png = png_out_dir / f"{img_id}.png"
                    width, height = _convert_dicom_to_png(found_path, target_png)
                    file_name = target_png.name
                else:
                    width, height = _read_image_size(found_path)
                    file_name = found_path.name

        reads = []
        for rad_id in sorted(rad_map.keys()):
            r_payload = rad_map[rad_id]
            reads.append(
                {
                    "rad_id": rad_id,
                    "labels": r_payload["labels"],
                    "signature": r_payload["signature"],
                    "boxes_px": r_payload["boxes"],
                    "cynaps_result": _to_cynaps_result(r_payload, width, height),
                }
            )

        records.append(
            {
                "image_id": img_id,
                "file_name": file_name,
                "width": width,
                "height": height,
                "stratum": classify_scan_stratum(rad_map),
                "reads": reads,
            }
        )

    manifest = {
        "source": "VinDr-CXR (annotations_train.csv — Nguyen et al., Scientific Data 2022)",
        "sampling_mode": "natural_population_proportions" if args.natural_distribution else "stratified_custom",
        "seed": args.seed,
        "count": len(records),
        "default_dims_used_when_images_absent": [args.default_width, args.default_height],
        "population_stats": pop_stats,
        "sample_stats": sample_stats,
        "scans": records,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Curated {len(records)} scans -> {out_path}")
    print(f"  Population disagreement rate: {pop_stats['disagreement_rate_pct']}% | kappa = {pop_stats['overall_fleiss_kappa']['kappa']}")
    print(f"  Sample disagreement rate:     {sample_stats['disagreement_rate_pct']}% | kappa = {sample_stats['overall_fleiss_kappa']['kappa']}")
    print("  NOTE: Report BOTH population and sample κ publicly so sampling is 100% transparent.")


def _compute_binary_roc_auc(y_true: List[int], y_score: List[float]) -> Optional[float]:
    """Exact rank-based ROC AUC (Mann-Whitney U) using pure stdlib, handling ties."""
    pos = sum(1 for y in y_true if y == 1)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return None
    paired = sorted(zip(y_score, y_true), key=lambda t: t[0])
    rank_sum = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i
        while j + 1 < n and paired[j + 1][0] == paired[i][0]:
            j += 1
        avg_rank = (i + j + 2) / 2.0  # 1-indexed average rank for ties
        for k in range(i, j + 1):
            if paired[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def _compute_binary_metrics(y_true: List[int], y_score: List[float], threshold: float) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    for yt, ys in zip(y_true, y_score):
        yp = 1 if ys >= threshold else 0
        if yp == 1 and yt == 1:
            tp += 1
        elif yp == 1 and yt == 0:
            fp += 1
        elif yp == 0 and yt == 1:
            fn += 1
        else:
            tn += 1
    auc = _compute_binary_roc_auc(y_true, y_score)
    sens = tp / (tp + fn) if (tp + fn) else None
    spec = tn / (tn + fp) if (tn + fp) else None
    prec = tp / (tp + fp) if (tp + fp) else None
    return {
        "n_pos": tp + fn,
        "n_neg": tn + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "auroc": round(auc, 4) if auc is not None else None,
        "sensitivity": round(sens, 4) if sens is not None else None,
        "specificity": round(spec, 4) if spec is not None else None,
        "precision": round(prec, 4) if prec is not None else None,
    }


def cmd_predict(args: argparse.Namespace) -> None:
    """Run batched open-source TorchXRayVision DenseNet-121 predictions (GPU if available)."""
    try:
        import numpy as np
        import skimage.io
        import torch
        import torchvision
        import torchxrayvision as xrv
    except ImportError as exc:
        raise SystemExit(
            f"Missing ML dependency ({exc}). Install in a dedicated venv (e.g. .venv-ml):\n"
            "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124\n"
            "  pip install torchxrayvision scikit-image"
        )

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"Loading TorchXRayVision ({args.weights}) on {device}...", flush=True)

    images_dir = Path(args.images_dir)
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        scans = manifest["scans"]
    elif args.csv:
        raw_scans, _ = parse_vindr_csv(Path(args.csv))
        scans = []
        for img_id, rad_map in sorted(raw_scans.items()):
            if len(rad_map) != 3:
                continue
            fname = None
            for ext in (".png", ".jpg", ".jpeg"):
                if (images_dir / f"{img_id}{ext}").exists():
                    fname = f"{img_id}{ext}"
                    break
            if fname is None:
                continue
            reads = [{"rad_id": rid, "labels": r["labels"], "signature": r["signature"]} for rid, r in sorted(rad_map.items())]
            scans.append({
                "image_id": img_id,
                "file_name": fname,
                "stratum": classify_scan_stratum(rad_map),
                "reads": reads,
            })
        print(f"Matched {len(scans)} 3-reader scans from {args.csv} against {images_dir}", flush=True)
    else:
        raise SystemExit("Pass either --manifest or (--csv + --images-dir).")

    model = xrv.models.DenseNet(weights=args.weights).to(device)
    model.eval()
    pathologies = list(model.pathologies)
    transform = torchvision.transforms.Compose(
        [xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)]
    )

    # Filter to present files
    present_scans = [s for s in scans if (images_dir / s["file_name"]).exists()]
    if args.max_scans:
        present_scans = present_scans[: args.max_scans]
    print(f"Running batched inference on {len(present_scans)} scan(s) (batch_size={args.batch_size})...", flush=True)

    predictions: Dict[str, Any] = {}
    class_y_true_maj: Dict[str, List[int]] = defaultdict(list)
    class_y_true_any: Dict[str, List[int]] = defaultdict(list)
    class_y_score: Dict[str, List[float]] = defaultdict(list)
    stratum_binary: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    mapped_set = set(VINDR_TO_XRV.keys())

    for start in range(0, len(present_scans), args.batch_size):
        batch_scans = present_scans[start : start + args.batch_size]
        tensors = []
        valid_scans = []
        for scan in batch_scans:
            img_path = images_dir / scan["file_name"]
            try:
                img = skimage.io.imread(str(img_path))
                img = xrv.datasets.normalize(img, 255)
                if img.ndim == 3:
                    img = img.mean(2)
                img = transform(img[None, ...])
                tensors.append(torch.from_numpy(img))
                valid_scans.append(scan)
            except Exception as exc:
                print(f"[WARN] Skipping {scan['image_id']}: {exc}", flush=True)

        if not tensors:
            continue

        batch_tensor = torch.stack(tensors).to(device)
        with torch.no_grad():
            probs_batch = model(batch_tensor).cpu().numpy()

        for scan, probs in zip(valid_scans, probs_batch):
            img_id = scan["image_id"]
            raw_scores = {p: round(float(s), 4) for p, s in zip(pathologies, probs)}
            read_sets = [set(r["labels"]) for r in scan["reads"]]

            flagged: List[str] = []
            top_score = 0.0
            for vindr_cls, xrv_names in VINDR_TO_XRV.items():
                cls_prob = max(raw_scores.get(name, 0.0) for name in xrv_names)
                if cls_prob > top_score:
                    top_score = cls_prob
                if cls_prob >= args.threshold:
                    flagged.append(vindr_cls)
                maj_pos = 1 if sum(1 for rs in read_sets if vindr_cls in rs) >= (len(read_sets) / 2.0) else 0
                any_pos = 1 if any(vindr_cls in rs for rs in read_sets) else 0
                class_y_true_maj[vindr_cls].append(maj_pos)
                class_y_true_any[vindr_cls].append(any_pos)
                class_y_score[vindr_cls].append(cls_prob)

            if not flagged:
                flagged = ["No finding"]

            maj_abnormal = sum(1 for rs in read_sets if rs & mapped_set) >= (len(read_sets) / 2.0)
            pred_abnormal = flagged != ["No finding"]
            st_key = scan.get("stratum", "unknown")
            if pred_abnormal and maj_abnormal:
                stratum_binary[st_key]["tp"] += 1
                stratum_binary["ALL"]["tp"] += 1
            elif pred_abnormal and not maj_abnormal:
                stratum_binary[st_key]["fp"] += 1
                stratum_binary["ALL"]["fp"] += 1
            elif not pred_abnormal and maj_abnormal:
                stratum_binary[st_key]["fn"] += 1
                stratum_binary["ALL"]["fn"] += 1
            else:
                stratum_binary[st_key]["tn"] += 1
                stratum_binary["ALL"]["tn"] += 1

            predictions[img_id] = {
                "model_version": f"torchxrayvision-{args.weights}",
                "threshold": args.threshold,
                "score": round(top_score, 4),
                "choices": sorted(flagged),
                "raw_scores": raw_scores,
                "cynaps_result": [
                    {
                        "type": "choices",
                        "from_name": "findings",
                        "to_name": "image",
                        "value": {"choices": sorted(flagged)},
                    }
                ],
            }

        done = min(start + args.batch_size, len(present_scans))
        if done % max(args.batch_size * 5, 50) == 0 or done == len(present_scans):
            print(f"  Progress: {done}/{len(present_scans)}", flush=True)

    per_class_metrics = {
        cls: {
            "vs_majority_consensus": _compute_binary_metrics(class_y_true_maj[cls], class_y_score[cls], args.threshold),
            "vs_any_reader": _compute_binary_metrics(class_y_true_any[cls], class_y_score[cls], args.threshold),
        }
        for cls in sorted(VINDR_TO_XRV.keys())
    }

    out = {
        "model_version": f"torchxrayvision-{args.weights}",
        "device": str(device),
        "threshold": args.threshold,
        "evaluated_scans": len(predictions),
        "binary_vs_reader_majority_mapped_classes": dict(stratum_binary["ALL"]),
        "binary_by_stratum": {k: dict(v) for k, v in sorted(stratum_binary.items()) if k != "ALL"},
        "per_class_metrics": per_class_metrics,
        "predictions": predictions,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    b = stratum_binary["ALL"]
    print(f"\nGenerated predictions for {len(predictions)} scans -> {out_path}")
    print(f"Binary (mapped classes) vs reader majority: TP={b['tp']} FP={b['fp']} FN={b['fn']} TN={b['tn']}")
    print("\nPer-class AUROC vs 3-reader majority consensus:")
    for cls, m in per_class_metrics.items():
        mj = m["vs_majority_consensus"]
        print(f"  {cls:20s} n_pos={mj['n_pos']:4d} AUROC={str(mj['auroc']):>6s} sens={str(mj['sensitivity']):>6s} spec={str(mj['specificity']):>6s} FN={mj['fn']} FP={mj['fp']}")


def _auth_headers(api_key: str) -> Dict[str, str]:
    """Match Cynaps' auth schemes: ApiKey (syn_*), JWT (eyJ*), or legacy DRF Token."""
    if api_key.startswith("syn_"):
        return {"Authorization": f"ApiKey {api_key}", "X-API-KEY": api_key}
    if api_key.startswith("eyJ") and api_key.count(".") == 2:
        return {"Authorization": f"Bearer {api_key}"}
    return {"Authorization": f"Token {api_key}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="VinDr-CXR Retrospective Benchmark for Cynaps")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download-physionet", help="Download ONLY curated .dicom files from PhysioNet VinDr-CXR")
    p_dl.add_argument("--manifest", default="data/vindr_cxr/curated_manifest.json")
    p_dl.add_argument("--version", default="1.0.0")
    p_dl.add_argument("--username", help="PhysioNet username (or set PHYSIONET_USER env var)")
    p_dl.add_argument("--password", help="PhysioNet password (or set PHYSIONET_PASS env var)")
    p_dl.add_argument("--out-dir", default="data/vindr_cxr/dicoms")
    p_dl.add_argument("--convert-dicom", action="store_true", help="Convert downloaded DICOMs to 8-bit PNGs")
    p_dl.add_argument("--png-out-dir", default="data/vindr_cxr/pngs")
    p_dl.add_argument("--update-manifest", action="store_true", help="Rewrite curated_manifest.json with exact real dims & bboxes")
    p_dl.add_argument("--use-cli", action="store_true", help="Use official `physionet download` CLI (run `physionet login` first)")
    p_dl.add_argument("--physionet-bin", help="Path to physionet CLI executable")
    p_dl.add_argument("--source", choices=["auto", "physionet", "aws"], default="auto")
    p_dl.add_argument("-j", "--jobs", type=int, default=4, help="Parallel downloads for --use-cli (1-8)")
    p_dl.add_argument("--dry-run", action="store_true", help="List files without downloading (--use-cli)")
    p_dl.set_defaults(func=cmd_download_physionet)

    p_an = sub.add_parser("analyze", help="Compute full-population Fleiss' kappa from annotations_train.csv")
    p_an.add_argument("--csv", required=True, help="Path to VinDr-CXR annotations_train.csv")
    p_an.add_argument("--require-raters", type=int, default=3)
    p_an.add_argument("--out", default="data/vindr_cxr/population_stats.json")
    p_an.set_defaults(func=cmd_analyze)

    p_cur = sub.add_parser("curate", help="Build a stratified subset manifest for Cynaps ingestion")
    p_cur.add_argument("--csv", required=True, help="Path to VinDr-CXR annotations_train.csv")
    p_cur.add_argument("--count", type=int, default=50, help="Subset size (50 dry run, 500-1000 study)")
    p_cur.add_argument("--seed", type=int, default=42)
    p_cur.add_argument("--require-raters", type=int, default=3)
    p_cur.add_argument("--natural-distribution", action="store_true", help="Sample proportionally to population strata")
    p_cur.add_argument("--normal-ratio", type=float, default=0.40)
    p_cur.add_argument("--pathology-ratio", type=float, default=0.30)
    p_cur.add_argument("--images-dir", help="Local dir containing <image_id>.png/.dicom files")
    p_cur.add_argument("--include-missing-images", action="store_true")
    p_cur.add_argument("--convert-dicom", action="store_true", help="Convert DICOMs to PNGs when curating")
    p_cur.add_argument("--png-out-dir", default="data/vindr_cxr/pngs")
    p_cur.add_argument("--default-width", type=int, default=2500)
    p_cur.add_argument("--default-height", type=int, default=3000)
    p_cur.add_argument("--out", default="data/vindr_cxr/curated_manifest.json")
    p_cur.set_defaults(func=cmd_curate)

    p_pred = sub.add_parser("predict", help="Run batched TorchXRayVision DenseNet-121 predictions (GPU auto-detected)")
    p_pred.add_argument("--manifest", help="Curated manifest JSON (or pass --csv for full Kaggle PNG folder)")
    p_pred.add_argument("--csv", help="Path to PhysioNet annotations_train.csv (for running directly on 1K-15K PNGs)")
    p_pred.add_argument("--images-dir", required=True)
    p_pred.add_argument("--weights", default="densenet121-res224-all")
    p_pred.add_argument("--threshold", type=float, default=0.55)
    p_pred.add_argument("--batch-size", type=int, default=32)
    p_pred.add_argument("--max-scans", type=int, help="Optional cap for quick timing tests")
    p_pred.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    p_pred.add_argument("--out", default="data/vindr_cxr/predictions.json")
    p_pred.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

