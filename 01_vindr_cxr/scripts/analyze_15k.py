import json
import argparse
from pathlib import Path
import numpy as np

import vindr_cxr_benchmark as vb

parser = argparse.ArgumentParser()
parser.add_argument("--csv", required=True, type=Path)
parser.add_argument("--predictions-15k", required=True, type=Path)
parser.add_argument("--predictions-50", required=True, type=Path)
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
p15 = json.loads(args.predictions_15k.read_text(encoding="utf-8"))
p50 = json.loads(args.predictions_50.read_text(encoding="utf-8"))
scans, _ = vb.parse_vindr_csv(args.csv)
preds15 = p15["predictions"]
preds50 = p50["predictions"]

print("=== 1. BINARY BY STRATUM (mapped classes, threshold=0.55) ===")
tot_b = p15["binary_vs_reader_majority_mapped_classes"]
pos_all = tot_b["tp"] + tot_b["fn"]
neg_all = tot_b["tn"] + tot_b["fp"]
print(f"  ALL                    n=15000 | TP={tot_b['tp']:4d} FN={tot_b['fn']:4d} (FNR={tot_b['fn']/pos_all*100:5.1f}%) | TN={tot_b['tn']:5d} FP={tot_b['fp']:4d} (FPR={tot_b['fp']/neg_all*100:5.1f}%)")
for k, v in p15["binary_by_stratum"].items():
    tot = sum(v.values())
    pos = v["tp"] + v["fn"]
    neg = v["tn"] + v["fp"]
    fnr = f"{v['fn']/pos*100:5.1f}%" if pos else "  N/A "
    fpr = f"{v['fp']/neg*100:5.1f}%" if neg else "  N/A "
    print(f"  {k:22s} n={tot:5d} | TP={v['tp']:4d} FN={v['fn']:4d} (FNR={fnr}) | TN={v['tn']:5d} FP={v['fp']:4d} (FPR={fpr})")

print("\n=== 2. DICOM vs 512px KAGGLE PNG PREDICTION PARITY (50 overlapping scans) ===")
diffs = []
for img_id, d50 in preds50.items():
    d15 = preds15.get(img_id)
    if not d15:
        continue
    for cls, xrv_names in vb.VINDR_TO_XRV.items():
        s50 = max(d50["raw_scores"].get(x, 0.0) for x in xrv_names)
        s15 = max(d15["raw_scores"].get(x, 0.0) for x in xrv_names)
        diffs.append((s50, s15))
arr50 = np.array([a for a, _ in diffs])
arr15 = np.array([b for _, b in diffs])
mae = float(np.mean(np.abs(arr50 - arr15)))
corr = float(np.corrcoef(arr50, arr15)[0, 1])
print(f"  Pairs compared: {len(diffs)} (50 scans x 12 classes) | Pearson r = {corr:.4f} | MAE = {mae:.4f} | max |diff| = {np.max(np.abs(arr50-arr15)):.4f}")

print("\n=== 3. PER-CLASS: DEFAULT (0.55) vs YOUDEN-OPTIMAL THRESHOLD + AUROC (N=15,000) ===")
aucs_maj = []
aucs_any = []
youden_results = {}
for cls, xrv_names in sorted(vb.VINDR_TO_XRV.items()):
    y_maj = []
    y_any = []
    scores = []
    for img_id, rad_map in sorted(scans.items()):
        read_sets = [set(r["labels"]) for r in rad_map.values()]
        y_maj.append(1 if sum(1 for rs in read_sets if cls in rs) >= 2 else 0)
        y_any.append(1 if any(cls in rs for rs in read_sets) else 0)
        raw = preds15[img_id]["raw_scores"]
        scores.append(max(raw.get(x, 0.0) for x in xrv_names))

    yt = np.array(y_maj)
    ys = np.array(scores)
    n_pos = int(yt.sum())
    n_neg = len(yt) - n_pos
    # Compute ROC curve across sorted unique thresholds (fast vectorized)
    order = np.argsort(-ys)
    yt_s = yt[order]
    ys_s = ys[order]
    tps = np.cumsum(yt_s)
    fps = np.cumsum(1 - yt_s)
    # Only keep last index of each tied score
    distinct = np.r_[np.where(np.diff(ys_s) != 0)[0], len(ys_s) - 1]
    tprs = tps[distinct] / max(n_pos, 1)
    fprs = fps[distinct] / max(n_neg, 1)
    j = tprs - fprs
    best_idx = int(np.argmax(j))
    best_thr = float(ys_s[distinct[best_idx]])
    best_sens = float(tprs[best_idx])
    best_spec = float(1.0 - fprs[best_idx])

    m_maj = p15["per_class_metrics"][cls]["vs_majority_consensus"]
    m_any = p15["per_class_metrics"][cls]["vs_any_reader"]
    if m_maj["auroc"] is not None:
        aucs_maj.append(m_maj["auroc"])
    if m_any["auroc"] is not None:
        aucs_any.append(m_any["auroc"])
    youden_results[cls] = {
        "n_pos_maj": n_pos,
        "n_pos_any": int(sum(y_any)),
        "auroc_maj": m_maj["auroc"],
        "auroc_any": m_any["auroc"],
        "default_sens": m_maj["sensitivity"],
        "default_spec": m_maj["specificity"],
        "youden_thr": round(best_thr, 4),
        "youden_sens": round(best_sens, 4),
        "youden_spec": round(best_spec, 4),
        "fn_default": m_maj["fn"],
        "fp_default": m_maj["fp"],
    }
    print(
        f"  {cls:19s} n={n_pos:4d} (any={sum(y_any):4d}) | "
        f"AUROC={m_maj['auroc']:.4f} (any={m_any['auroc']:.4f}) | "
        f"@0.55 sens={m_maj['sensitivity']*100:4.1f}% spec={m_maj['specificity']*100:5.1f}% | "
        f"@Youden({best_thr:.3f}) sens={best_sens*100:5.1f}% spec={best_spec*100:5.1f}%"
    )

print(f"\n  Macro AUROC (all 12 mapped classes vs majority): {np.mean(aucs_maj):.4f}")
print(f"  Macro AUROC (all 12 mapped classes vs any reader): {np.mean(aucs_any):.4f}")

print("\n=== 4. UNANIMOUS 3/3 PNEUMOTHORAX & CARDIOMEGALY MISSES (TOP EXAMPLES) ===")
for target_cls in ("Pneumothorax", "Cardiomegaly", "Consolidation"):
    xrv_names = vb.VINDR_TO_XRV[target_cls]
    unanimous_misses = []
    for img_id, rad_map in scans.items():
        if all(target_cls in r["labels"] for r in rad_map.values()):
            prob = max(preds15[img_id]["raw_scores"].get(x, 0.0) for x in xrv_names)
            if prob < 0.55:
                unanimous_misses.append((prob, img_id))
    unanimous_misses.sort()
    n_unanimous = sum(1 for rad_map in scans.values() if all(target_cls in r["labels"] for r in rad_map.values()))
    print(f"  {target_cls}: {len(unanimous_misses)}/{n_unanimous} UNANIMOUS (3/3 radiologist) cases missed at 0.55! Lowest probs: {[(i[:10], round(p,4)) for p, i in unanimous_misses[:3]]}")

out_summary = {
    "dicom_vs_png_50_parity": {
        "pairs": len(diffs),
        "pearson_r": round(corr, 4),
        "mae": round(mae, 4),
        "max_abs_diff": round(float(np.max(np.abs(arr50 - arr15))), 4),
    },
    "macro_auroc_vs_majority": round(float(np.mean(aucs_maj)), 4),
    "macro_auroc_vs_any_reader": round(float(np.mean(aucs_any)), 4),
    "youden_calibration": youden_results,
    "binary_by_stratum": p15["binary_by_stratum"],
}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
print(f"Saved -> {args.out}")
