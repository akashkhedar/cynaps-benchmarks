"""Render auditable WSI study results without extrapolating unlabelled scores."""
import argparse
from pathlib import Path
import json


def fmt(x):
    return "N/A" if x is None else f"{x:.3f}"


def render(results):
    d=json.loads((results/"summary.json").read_text())
    slides=d["slides"]
    pending=d["pending"]
    report=["# Cynaps whole-slide robustness benchmark V2",
            "",
            "## Status", "",
            f"Executed frozen-model inference on **{len(slides)} whole-slide images**. " +
            (f"Pending input slides: {', '.join(pending)}." if pending else "All selected pilot inputs evaluated."),
            "",
            "## Design", "",
            "Native 224 × 224 level-zero regions are drawn from tissue-positive slide thumbnails, then checked for at least 55% tissue. CAMELYON16 also supplies lesion-enriched regions using its polygon annotations. Only independently sampled regions contribute to slide scores and repeated-bag summaries. The model is the published MONAI ResNet18 metastasis detector, frozen at its original weights and intensity scaling.",
            "",
            "Conditions pair the same region across H/E perturbation, blur (sigma 1.25), 224→112→224 bilinear resampling, JPEG quality 50, and a centered 448→224 field-of-view shift. The last condition changes tissue coverage and is excluded from labelled local tile comparisons. True scanner changes and serial section differences are outside this experiment.",
            "",
            "Slide scores use deterministic max and top-10% mean pooling of sampled patch scores. Repeated bags draw 30 fixed half-size subsets; their max-score range describes sampling instability. This is an exploratory multiple-instance pooling baseline, with no trained CLAM/ABMIL head. TCGA-LUAD is out-of-domain for the lymph-node metastasis classifier; scores are only used for paired stability and embedding drift.",
            "",
            "## Acquired slide manifest", "",
            "| Dataset | Slide | Site | Label | Native dimensions | MPP | Tiles |",
            "|---|---|---|---|---:|---:|---:|"]
    for s in slides:
        report.append(f'| {s["dataset"]} | {s["slide_id"]} | {s["center"] or "N/A"} | {s["label"] if s["label"] is not None else "N/A"} | {s["width"]} × {s["height"]} | {fmt(s["mpp"])} | {s["tiles"]} |')
    for dataset,conditions in d["datasets"].items():
        worst_condition,worst=max(((k,v) for k,v in conditions.items() if k!="baseline"),key=lambda item:item[1]["mean_abs_score_delta"])
        report += ["",f"## {dataset} paired stability","",
                   f"The largest mean absolute paired detector-score change was **{worst['mean_abs_score_delta']:.3f}** under {worst_condition}, with **{100*worst['fraction_delta_gt_0_20']:.1f}%** of uniformly sampled patches changing by more than 0.20.","",
                   "| Condition | Mean absolute score change | Fraction >0.20 | Mean feature cosine | Mean bag max range |",
                   "|---|---:|---:|---:|---:|"]
        for c,m in conditions.items():
            report.append(f'| {c} | {fmt(m["mean_abs_score_delta"])} | {fmt(m["fraction_delta_gt_0_20"])} | {fmt(m["mean_embedding_cosine"])} | {fmt(m["mean_bag_max_range"])} |')
        if dataset=="CAMELYON16":
            baseline=conditions["baseline"]
            positives=[s for s in baseline["slide_scores"] if s["label"]==1]
            below=sum(s["max_score"]<.5 for s in positives)
            report += ["", "**Labelled local tile results (uniform + lesion-enriched sample)**","",
                       "| Condition | Eligible tiles | Positive tiles | Accuracy | AUC | Tumor-tile Dice | Sampled-slide AUC |",
                       "|---|---:|---:|---:|---:|---:|---:|"]
            for c,m in conditions.items():
                if "tile_auc" not in m: continue
                report.append(f'| {c} | {m["labelled_tiles"]} | {m["positive_tiles"]} | {fmt(m["tile_accuracy"])} | {fmt(m["tile_auc"])} | {fmt(m["coarse_tumor_tile_dice"])} | {fmt(m["sampled_slide_auc"])} |')
            report += ["","Tumor-tile Dice is binary agreement on sampled tile locations, using a 50% tumor-coverage label threshold and 0.5 score threshold. Mixed tiles with nonzero tumor coverage below 50% are excluded. It is a coarse tumor-map metric, not pixel-level contour segmentation. Sampled-slide AUC is descriptive only with this small site/class-balanced cohort."]
            report += ["",f"**Sampling sensitivity:** Baseline local tile AUC was {fmt(baseline['tile_auc'])}, whereas the independently sampled slide max-score AUC was {fmt(baseline['sampled_slide_auc'])}. {below} of {len(positives)} positive slides had sampled maximum score below 0.5. The 0.5 value is illustrative and is not a validated slide classification cutoff. Lesion-enriched tiles are excluded from slide pooling; sparse focal lesions can be missed by a 64-region sample."]
    nuclei=results/"nuclei_summary.json"
    if nuclei.exists():
        n=json.loads(nuclei.read_text())
        report += ["","## Nuclei instance-mask stability (StarDist)","",
                   "No independent nuclei ground truth was supplied for these whole slides. Dice and instance F1 compare shifted model masks with the same model's baseline mask; high agreement can coexist with inaccurate masks.",""]
        for dataset,conditions in n["datasets"].items():
            report += [f"### {dataset}","","| Condition | Patches | Mean consistency Dice | Mean instance consistency F1 | Mean absolute nucleus-count change |","|---|---:|---:|---:|---:|"]
            for c,m in conditions.items():
                report.append(f'| {c} | {m["patches"]} | {fmt(m["mean_consistency_dice"])} | {fmt(m["mean_instance_consistency_f1"])} | {fmt(m["mean_absolute_count_change"])} |')
            report.append("")
    else:
        report += ["","## Nuclei stability","", "StarDist run pending. No measurements available."]
    report += ["","## Representative score failures","", "Largest paired per-region score changes on each slide (illustrative, not random examples).",""]
    for item in sorted(d["failure_examples"],key=lambda row:-row["delta"])[:8]:
        report += [f'**{item["slide_id"]} · {item["condition"]} · absolute score change {fmt(item["delta"])}**',"",f'![Paired example]({item["file"]})',""]
    report += ["## Interpretation and limitations","",
               "- The comparison measures the same frozen model across different tissues and data domains; differences may reflect domain shift, slide properties, sampling and underlying morphology rather than a particular scanner or cause.",
               "- The CAMELYON16 pilot uses the smallest available test slide within each site/class stratum to cap cost; TCGA-LUAD selects six distinct cases from small diagnostic SVS files. Size-based selection may bias the results.",
               "- No claim of clinical validation is supported. Slide and region counts are not independent patient counts; the CAMELYON16 inference subset is limited, and no calibrated threshold is claimed.",
               "- Synthetic shifts and sampled bags do not substitute for same-block adjacent cut data. TCGA-LUAD has no metastasis reference label suitable for this model, so no accuracy, AUC or ground-truth segmentation score is reported for it.",
               "- A trained MIL aggregator and independently validated pathology foundation-model comparison require an appropriately licensed checkpoint and dataset-specific evaluation protocol.",
               "",
               "## Reproducibility", "",
               f'Seed: {d["seed"]}; requested uniform regions per slide: {d["requested_tiles_per_slide"]}; MONAI weights SHA256: {d["weights_sha256"]}. The JSON and CSV include exact slide, region, model, condition and score information.',
               "",
               "Sources: [CAMELYON16](https://camelyon16.grand-challenge.org/Data/), [AWS Open Data](https://registry.opendata.aws/camelyon/), [NCI GDC](https://portal.gdc.cancer.gov/projects/TCGA-LUAD), [MONAI model](https://huggingface.co/MONAI/pathology_tumor_detection), [StarDist](https://github.com/stardist/stardist).",""]
    (results/"report.md").write_text("\n".join(report),encoding="utf8")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,default=Path("results/full"));a=p.parse_args();render(a.results)
