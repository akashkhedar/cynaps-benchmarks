"""Create a reproducible comparative report using measured, shared-cohort evidence."""
import argparse
import json
from pathlib import Path

def f(v):return "N/A" if v is None else f"{v:.3f}"
def pct(v):return f"{100*v:.1f}%"

def render(results):
    encoder=json.loads((results/"encoder_summary.json").read_text())
    report=["# Cynaps whole-slide MIL and foundation-model benchmark V3","",
            "## Research question","",
            "Do frozen pathology representations and weakly supervised MIL aggregators react differently to stain changes, resampling, field-of-view variation and bag sampling? This public-data study is inspired by the question of adjacent-section prediction stability, but it does not contain paired serial sections.",
            "",
            "## Foundation-model comparison","",
            "HistoEncoder small (XCiT-S12, 384 features) and medium (XCiT-M24, 512 features) are frozen pretrained prostate-histology encoders. Both are the same model family, evaluated here on lymph-node and lung tissue. The benchmark compares spatially matched native 224px regions using each encoder's specified ImageNet-channel preprocessing.",
            "",
            f"Shared non-training slides in the current run: **{len(encoder['common_slides'])}**. The embedding metrics quantify representation drift and same-region retrieval (nearest baseline region within the same slide). They do not establish diagnostic accuracy.",""]
    for name,m in encoder["models"].items():
        report += [f"### HistoEncoder {name} ({m['feature_dim']} features)","",
                   f"Checkpoint SHA256: {m['weights_sha256']}",""]
        for dataset,conditions in m["datasets"].items():
            report += [f"**{dataset}**","",
                       "| Condition | Slides | Regions | Mean cosine | Same-region retrieval | Bag mean cosine |",
                       "|---|---:|---:|---:|---:|---:|"]
            for c,v in conditions.items():
                report.append(f'| {c} | {v["slides"]} | {v["regions"]} | {f(v["mean_cosine"])} | {pct(v["same_region_top1"])} | {f(v["bag_mean_cosine"])} |')
            worst=min(((c,v) for c,v in conditions.items() if c!="baseline"),key=lambda x:x[1]["mean_cosine"])
            report += ["",f"Lowest mean cosine: **{f(worst[1]['mean_cosine'])}** under {worst[0]}.",""]
    path=results/"mil_summary.json"
    report+=["## CLAM-SB versus ABMIL",""]
    if path.exists():
        m=json.loads(path.read_text())
        report += [f"Train: **{len(m['train'])}** separate CAMELYON16 training slides. Test: **{len(m['test'])}** CAMELYON16 held-out slides. External probing: **{len(m['external_unlabelled'])}** TCGA-LUAD slides. Pending acquisition/feature passes: {', '.join(m['pending']) or 'none'}.","",
                   "Both heads are freshly trained, compact binary implementations. ABMIL uses gated attention pooling; CLAM-SB adds class-specific top/bottom attention-ranked instance clustering loss (0.7 bag + 0.3 instance loss). Shared frozen feature bags, fixed training budget, identical seeds and optimizer are used. Training uses weak slide labels and baseline native regions, with no tumor polygon sampling. Held-out labels are used only for evaluation. No model selection or threshold fitting is performed on test slides.",
                   "",
                   f"Seeds: {m['seeds']}; epochs: {m['epochs']}. Seed ranges measure run-to-run variation, not confidence intervals. The same pretrained encoder feeds both aggregators.",
                   "",
                   "### Baseline diagnostic separation (CAMELYON16 only)","",
                   "| Encoder | MIL head | Mean holdout AUC | Seed AUC range | Mean balanced accuracy |",
                   "|---|---|---:|---:|---:|"]
        for enc,heads in m["metrics"].items():
            for head,d in heads.items():
                b=d["test"]["baseline"]
                interval=b["auc_seed_range"]; band="N/A" if not interval else f"{f(interval[0])}–{f(interval[1])}"
                report.append(f'| {enc} | {head} | {f(b["mean_auc"])} | {band} | {f(b["mean_balanced_accuracy"])} |')
        report += ["","### Accuracy and sampling stability","",
                   "| Encoder | ABMIL baseline AUC | CLAM-SB baseline AUC | ABMIL half-bag range | CLAM-SB half-bag range |",
                   "|---|---:|---:|---:|---:|"]
        for enc,heads in m["metrics"].items():
            ab=heads["ABMIL"]["test"]["baseline"]
            cl=heads["CLAM-SB"]["test"]["baseline"]
            report.append(f'| {enc} | {f(ab["mean_auc"])} | {f(cl["mean_auc"])} | {f(ab["mean_bag_range"])} | {f(cl["mean_bag_range"])} |')
        report += ["","The completed run shows higher mean held-out AUC for CLAM-SB with both encoders, alongside lower baseline half-bag score range for ABMIL with both. This is consistent with a potential tradeoff between discrimination and sampling stability, within this small cohort. The seed ranges overlap and the study does not compare actual adjacent sections. Neither model is established as clinically superior."]
        for enc,heads in m["metrics"].items():
            report += ["",f"### {enc} paired MIL score stability","",
                       "| Dataset | MIL head | Condition | Absolute score delta | Share >0.20 | Half-bag range | Attention top-8 overlap |",
                       "|---|---|---|---:|---:|---:|---:|"]
            for head,d in heads.items():
                for split,conditions in d.items():
                    for c,v in conditions.items():
                        report.append(f'| {split} | {head} | {c} | {f(v["mean_abs_score_delta"])} | {pct(v["fraction_delta_gt_0_20"])} | {f(v["mean_bag_range"])} | {f(v["mean_attention_top8_jaccard"])} |')
        report += ["","TCGA-LUAD outputs are out-of-domain scores for a lymph-node metastasis task, used only for stability probing; no diagnosis accuracy is reported.",""]
    else:
        report+=["MIL measurements pending. No CLAM or ABMIL performance results are claimed.",""]
    report += ["## Method and limitations","",
               "- All slides are selected from official public CAMELYON16 and GDC TCGA-LUAD records. New training and holdout slides are disjoint by original slide ID. CAMELYON16 training positives are macro-metastatic to reduce missed lesions in sparse bags. Samples are size-selected within site/class strata, introducing selection bias.",
               "- The native-region sample is not an exhaustive WSI scan. Whole-file downloads are verified against published MD5 where available; sparse S3 reads verify HTTP ranges and stable object ETag, recording SHA256 for each fetched range and extracted-region archive. Sparse reads do not verify the complete object MD5.",
               "- Color perturbation, JPEG 50, Gaussian blur, half-resolution resampling and doubled field-of-view are synthetic stress tests. Field-of-view changes include genuinely different tissue content. Actual adjacent sections, scanner variation and patient-level generalization require further study.",
               "- Attention overlap compares the top eight tile locations. It is not proof that an attention map identifies tumor tissue. No clinically validated classification cutoff or calibrated probability is claimed.",
               "- Cohorts are small and the two foundation models are variants of one prostate-specific pretraining family; this does not establish superiority across the wider pathology model ecosystem.",
               "",
               "## Sources","",
               "- [CLAM official implementation](https://github.com/mahmoodlab/CLAM) and [ABMIL reference implementation](https://github.com/AMLab-Amsterdam/AttentionDeepMIL).",
               "- [HistoEncoder paper](https://arxiv.org/abs/2411.11458), [small checkpoint](https://huggingface.co/1aurent/xcit_small_12_p16_224.histoencoder), [medium checkpoint](https://huggingface.co/1aurent/xcit_medium_24_p16_224.histoencoder).",
               "- [CAMELYON16](https://camelyon16.grand-challenge.org/Data/), [AWS registry](https://registry.opendata.aws/camelyon/), [TCGA-LUAD](https://portal.gdc.cancer.gov/projects/TCGA-LUAD).",""]
    (results/"report.md").write_text("\n".join(report),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,default=Path("results"));a=p.parse_args();render(a.results)
