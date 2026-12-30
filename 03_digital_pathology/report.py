"""Render a standalone evidence report, including run status and actual failure panels."""
import argparse
import base64
import html
import json
from pathlib import Path

SOURCES = [
    ("PathMNIST data and metadata", "https://doi.org/10.5281/zenodo.10519652"),
    ("MedMNIST official model archive", "https://doi.org/10.5281/zenodo.7782113"),
    ("MedMNIST reference implementation", "https://github.com/MedMNIST/experiments"),
    ("NuInsSeg dataset", "https://doi.org/10.5281/zenodo.10518968"),
    ("NuInsSeg study", "https://doi.org/10.1038/s41597-024-03117-2"),
    ("StarDist reference implementation and pretrained models", "https://github.com/stardist/stardist"),
]


def esc(value):
    return html.escape(str(value))


def pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def section(task, folder, destination):
    title = "Tissue classification" if task == "classification" else "Nuclei instance segmentation"
    source = folder / "summary.json"
    if not source.is_file():
        return f"<section><h2>{title}</h2><p class='pending'>Real-data inference pending. No measured results available.</p></section>"
    result = json.loads(source.read_text(encoding="utf-8"))
    if result["task"] != task:
        raise ValueError(f"Unexpected task in {source}")
    primary = "accuracy" if task == "classification" else "panoptic_quality"
    secondary = ["macro_f1", "balanced_accuracy", "flipped_rate", "new_error_rate"] if task == "classification" else ["dice", "iou", "instance_f1"]
    headers = "".join(f"<th>{esc(name.replace('_', ' ').title())}</th>" for name in [primary, *secondary])
    rows = []
    for condition, metrics in result["metrics"].items():
        cells = "".join(f"<td>{pct(metrics[name])}</td>" for name in [primary, *secondary])
        low, high = metrics[primary + "_delta_ci95"]
        rows.append(f"<tr><td>{esc(condition.replace('_', ' '))}</td>{cells}<td>{100 * metrics[primary + '_delta']:+.2f} pp</td><td>{pct(low)} to {pct(high)}</td></tr>")
    baseline = result["metrics"]["baseline"][primary]
    worst_condition, worst_metrics = min(((k, v) for k, v in result["metrics"].items() if k != "baseline"),
                                         key=lambda item: item[1][primary])
    change = 100 * (worst_metrics[primary] - baseline)
    finding = (f"Baseline {primary.replace('_', ' ')} was {pct(baseline)}. The lowest shifted value was "
               f"{pct(worst_metrics[primary])} under {worst_condition.replace('_', ' ')} ({change:+.2f} percentage points).")
    best_condition, best_metrics = max(((k, v) for k, v in result["metrics"].items() if k != "baseline"),
                                       key=lambda item: item[1][primary])
    if best_metrics[primary] > baseline:
        finding += (f" The highest shifted value was {pct(best_metrics[primary])} under "
                    f"{best_condition.replace('_', ' ')} ({100 * (best_metrics[primary] - baseline):+.2f} percentage points).")
    figures = []
    for example in result["failure_examples"]:
        encoded = base64.b64encode((folder / example["file"]).read_bytes()).decode("ascii")
        figures.append(f"<figure><img alt='Paired model failure example' src='data:image/png;base64,{encoded}'><figcaption>{esc(example['id'])} · {esc(example['condition'])} · drop {100 * example['drop']:.1f} pp</figcaption></figure>")
    examples = "".join(figures) or "<p>No positive degradation examples among evaluated cases.</p>"
    sampling = ("One seeded case per organ, across 31 organs. " if task == "segmentation" and result["sample_count"] == 31 else "")
    return (f"<section><h2>{title}</h2><p>{result['sample_count']} paired test images evaluated. {sampling}"
            f"All shifts use the same cases and fixed weights.</p><p><strong>{esc(finding)}</strong></p><div class='table'><table><thead><tr>"
            f"<th>Condition</th>{headers}<th>Change vs baseline</th><th>95% paired interval</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div><h3>Failure gallery</h3>{examples}"
            f"<details><summary>Run provenance</summary><pre>{esc(json.dumps(result['provenance'], indent=2))}</pre></details></section>")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classification", type=Path, default=Path("results/classification_full"))
    p.add_argument("--segmentation", type=Path, default=Path("results/segmentation"))
    p.add_argument("--output", type=Path, default=Path("results/report.html"))
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    complete = all((folder / "summary.json").is_file() for folder in [args.classification, args.segmentation])
    status = "Completed empirical run" if complete else "Partial / pending empirical run"
    sources = "".join(f"<li><a href='{esc(url)}'>{esc(name)}</a></li>" for name, url in SOURCES)
    content = f"""<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>Cynaps | Digital pathology robustness benchmark</title>
<style>
body{{margin:0;background:#f4f6f7;color:#18252c;font:16px/1.6 Arial,sans-serif}}main{{max-width:1120px;margin:auto;padding:50px 28px}}header{{border-top:5px solid #087e80;padding:28px 0 20px}}h1{{font-size:38px;line-height:1.15;margin:8px 0}}h2{{font-size:25px;margin:0 0 10px}}h3{{font-size:19px}}.eyebrow{{font:bold 13px Arial;letter-spacing:2px;color:#087e80}}section{{background:white;border:1px solid #d7e1e4;border-radius:8px;padding:26px;margin:15px 0}}.pending{{color:#91641c;font-weight:bold}}.table{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:12px 9px;border-bottom:1px solid #e1e8e9;text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}th{{background:#e9f1f1}}figure{{margin:20px 0;border:1px solid #d7e1e4;padding:8px}}img{{max-width:100%}}figcaption{{font-size:13px}}a{{color:#087e80}}pre{{overflow:auto}}@media print{{body{{background:white}}main{{padding:0}}section{{break-inside:avoid}}}}
</style></head><body><main><header><div class='eyebrow'>CYNAPS / TECHNICAL EVALUATION</div><h1>Digital pathology robustness benchmark</h1><p>Independent stress testing of pretrained tissue classification and nuclei instance segmentation models.</p><strong>{status}</strong></header>
<section><h2>Experimental design</h2><p>PathMNIST official test split, nine colorectal tissue categories, and NuInsSeg nuclei instance annotations with ambiguous pixels excluded. The pretrained MedMNIST ResNet-18 and StarDist H&amp;E models are frozen. Conditions consist of H/E stain component scaling (0.75× and 1.25×), Gaussian blur, half-resolution resampling, and JPEG quality 50. Baselines receive identical inference preprocessing with no synthetic perturbation.</p><p>Metrics use paired images. Confidence intervals bootstrap individual classification patches or segmentation organ groups. Failure examples show the largest observed primary-metric drops per condition, up to three.</p></section>
{section('classification', args.classification, args.output)}{section('segmentation', args.segmentation, args.output)}
<section><h2>Interpretation and limitations</h2><p>Synthetic shifts are controlled stress scenarios rather than measured scanner or laboratory distributions. PathMNIST images are already reduced to 28 pixels. Patch-level confidence intervals cannot account for patient clustering where identifiers are unavailable. Organ-group intervals are exploratory and limited by the number of sampled groups. Training overlap with NuInsSeg has not been independently audited. This benchmark evaluates research models and does not establish clinical validity.</p></section>
<section><h2>References and reproducibility</h2><ul>{sources}</ul><p>Per-case evidence, manifest, model hashes, dependency versions, seed, and metrics are captured in the corresponding run artifacts.</p></section></main></body></html>"""
    args.output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
