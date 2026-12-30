We didn't have a paid hospital pilot yet. That's the honest reason this benchmark exists.

When you build a validation and consensus platform for medical AI, you can only stare at synthetic toy data for so long before you wonder if any of it holds up on real clinical work. So I pulled the public `VinDr-CXR` training set (15,000 chest X-rays, 69,052 annotation rows, 17 anonymized radiologists, every single scan read independently by 3 readers), ran an open-source model across all 15,000 images, and pushed a stratified 50-scan subset through our own Cynaps pipeline to see what broke.

A few things broke. And a few numbers surprised me enough that I figured I should just write them down plainly.

> **Disclosure:** This is a retrospective audit of existing anonymized radiologist annotations from the public `VinDr-CXR` training set (Nguyen et al., *Scientific Data*, 2022). **Cynaps did not recruit these radiologists.** No raw patient chest X-rays appear in this post, in line with PhysioNet access terms. Individual cases are referenced only by anonymized `image_id` prefixes and aggregate statistics.

---

## 1. On Abnormal Scans, Three Radiologists Rarely Agreed on the Exact Label

First, I wanted to see how often experienced readers actually agree with each other before an AI model even enters the picture.

Across the 15,000 scans in `annotations_train.csv` (each with exactly 3 independent readers from a 17-reader pool):

| Metric | Value |
|---|---|
| Total scans with 3-reader overlap | 15,000 (100%) |
| Unanimous "No finding" | 10,478 (69.85%) |
| Abnormal scans (at least 1 reader flagged a finding) | 4,522 (30.15%) |
| Unanimous exact pathology match | 669 (14.79% of abnormal scans) |
| Split decisions (exact label-set disagreement) | 3,853 (25.69% overall; **85.21% of abnormal scans**) |
| Normal vs. abnormal split | 128 (0.85%) |
| Exact-signature Fleiss' κ (overall) | **0.5635** (observed 78.19% vs. chance 50.03%, z = 89.25) |
| Macro per-class binary Fleiss' κ (23 classes) | **0.4686** |

Look at that gap. On whether a scan is completely normal, the readers almost never split: `No finding` hits a Fleiss' κ of 0.9863, with only 128 normal-vs-abnormal disagreements out of 15,000 scans.

But once at least one radiologist sees *something*, agreement falls apart fast. Out of 4,522 abnormal scans, all three readers produced the exact same set of findings only 669 times. The other 3,853 scans (85.21%) were splits.

![Binary Fleiss' kappa across all 23 VinDr-CXR classes color-coded by Landis and Koch band](../charts/01_fleiss_kappa_23_classes.png)

Here is the full breakdown across all 23 classes:

| Class | Prevalence | Split Scans | Observed Agr. | Fleiss' κ | Landis & Koch Band |
|---|---:|---:|---:|---:|---|
| No finding | 70.41% | 128 | 99.43% | 0.9863 | Almost Perfect |
| Cardiomegaly | 12.07% | 1,019 | 95.47% | 0.7866 | Substantial |
| Aortic enlargement | 15.97% | 1,354 | 93.98% | 0.7758 | Substantial |
| Pneumothorax | 0.44% | 51 | 99.77% | 0.7426 | Substantial |
| Pleural effusion | 4.69% | 599 | 97.34% | 0.7023 | Substantial |
| Pulmonary fibrosis | 7.27% | 988 | 95.61% | 0.6743 | Substantial |
| Mediastinal shift | 0.60% | 115 | 99.49% | 0.5715 | Moderate |
| Rib fracture | 0.33% | 71 | 99.68% | 0.5251 | Moderate |
| Nodule/Mass | 3.18% | 660 | 97.07% | 0.5236 | Moderate |
| Lung cavity | 0.18% | 42 | 99.81% | 0.4741 | Moderate |
| ILD | 1.38% | 326 | 98.55% | 0.4668 | Moderate |
| Pleural thickening | 7.24% | 1,645 | 92.69% | 0.4555 | Moderate |
| Infiltration | 2.11% | 522 | 97.68% | 0.4381 | Moderate |
| Calcification | 1.54% | 401 | 98.22% | 0.4115 | Moderate |
| Lung Opacity | 4.54% | 1,164 | 94.83% | 0.4037 | Moderate |
| Atelectasis | 0.59% | 169 | 99.25% | 0.3633 | Fair |
| Consolidation | 1.12% | 322 | 98.57% | 0.3551 | Fair |
| Other lesion | 3.65% | 1,027 | 95.44% | 0.3512 | Fair |
| Emphysema | 0.22% | 75 | 99.67% | 0.2558 | Fair |
| Enlarged PA | 0.35% | 127 | 99.44% | 0.1831 | Slight |
| Lung cyst | 0.08% | 32 | 99.86% | 0.1572 | Slight |
| Clavicle fracture | 0.06% | 26 | 99.88% | 0.1029 | Slight |
| Edema | 0.03% | 13 | 99.94% | 0.0711 | Slight (prevalence paradox) |

One trap jumps right off that table. `Edema` shows 99.94% raw agreement, which sounds great until you realize its κ is 0.0711. Positive prevalence is 0.03%, and 13 of its 14 positive votes landed on split scans. If you evaluate rare clinical findings with naive percent agreement, they basically disappear behind the negatives.

---

## 2. A Default 0.55 Threshold Missed Every Single Unanimous Pneumothorax

Next, I ran `TorchXRayVision DenseNet-121` (`densenet121-res224-all`, CUDA on an RTX 2050, batch size 32) across all 15,000 scans from the `512×512` Kaggle PNG mirror. To be clear: this is an open-source research baseline, not a cleared clinical device. I mapped the 12 clinically overlapping classes between `VinDr-CXR` and `TorchXRayVision` (leaving out `Enlarged PA`, since it is not the same thing as `Enlarged Cardiomediastinum`).

On paper, ranking performance looked decent. Macro AUROC came out to **0.8458** against the 3-reader majority (≥2/3) and **0.8214** against the any-reader union (≥1/3).

Then I checked what actually happened at a fixed `0.55` decision threshold.

- **Pneumothorax:** 45 scans had 3/3 radiologists agreeing it was present. The model missed **45 out of 45** at `0.55`. (Across all 58 majority-positive cases, sensitivity was literally 0.0%.) Examples: `69a3e19744` scored `p = 0.0880`, and `7307f00233` scored `p = 0.1076`.
- **Cardiomegaly:** 1,297 unanimous 3/3 scans. Missed **543 out of 1,297** (41.9%). Examples: `9b12521fa4` scored `p = 0.0320`, and `61f8bb57e6` scored `p = 0.0328`.
- **Consolidation:** 31 unanimous 3/3 scans. Missed **23 out of 31** (74.2%). Examples: `95b9f6b4e2` scored `p = 0.1387`, and `dcb081bb5e` scored `p = 0.2198`.

Calibrating each class with Youden's J threshold fixes a lot of that, and also makes it obvious where calibration *can't* save you.

![Sensitivity of TorchXRayVision DenseNet-121 at default 0.55 threshold versus Youden-optimal threshold](../charts/02_threshold_calibration.png)

| Class | n_pos (≥2/3) | AUROC (maj) | AUROC (any) | @0.55 Sens / Spec | Youden Thr | @Youden Sens / Spec |
|---|---:|---:|---:|---|---:|---|
| Pleural effusion | 634 | 0.9239 | 0.8709 | 65.9% / 96.6% | 0.367 | 83.3% / 87.5% |
| Consolidation | 121 | 0.9224 | 0.9144 | 27.3% / 98.5% | 0.310 | 91.7% / 80.1% |
| Cardiomegaly | 1,817 | 0.9113 | 0.8883 | 48.8% / 96.0% | 0.317 | 88.3% / 79.1% |
| Lung Opacity | 547 | 0.8784 | 0.8308 | 58.0% / 93.1% | 0.394 | 79.7% / 81.4% |
| Infiltration | 245 | 0.8560 | 0.8171 | 58.4% / 90.1% | 0.529 | 77.6% / 78.2% |
| Pneumothorax | 58 | 0.8444 | 0.8266 | **0.0%** / 99.9% | 0.423 | **81.0%** / 78.1% |
| Pleural thickening | 882 | 0.8388 | 0.8233 | 17.2% / 98.9% | 0.400 | 78.3% / 75.4% |
| Emphysema | 14 | 0.8072 | 0.7795 | 14.3% / 100.0% | 0.506 | 64.3% / 93.5% |
| Nodule/Mass | 409 | 0.7968 | 0.7668 | 37.9% / 95.4% | 0.508 | 65.3% / 79.2% |
| Pulmonary fibrosis | 1,017 | 0.7374 | 0.7435 | 16.2% / 97.4% | 0.512 | 56.7% / 79.7% |
| Atelectasis | 62 | 0.6430 | 0.6613 | 17.7% / 91.3% | 0.215 | 88.7% / 39.7% |
| Edema (excluded) | 1 | 0.9903 | 0.9345 | 0.0% / 99.7% | 0.514 | 100.0% / 99.0% |

Note on `Edema`: there was only **one** majority-positive scan in the entire 15,000-scan set (`n_pos = 1`). An AUROC of 0.9903 on a single case means nothing statistically, so I dropped `Edema` from the model conclusions and the calibration chart.

For `Pneumothorax` (0.0% to 81.0% sensitivity at `0.423`), `Cardiomegaly` (48.8% to 88.3% at `0.317`), and `Consolidation` (27.3% to 91.7% at `0.310`), the model already had decent signal. The default cutoff was just way too high.

For `Atelectasis` (AUROC 0.6430) and `Pulmonary fibrosis` (AUROC 0.7374), lowering the threshold just trades missed cases for floods of false alarms. To hit 88.7% sensitivity on `Atelectasis`, specificity collapses to 39.7%. Threshold tuning can't invent signal that the weights don't have.

---

## 3. Where the AI's False Positives Jump

Splitting the binary predictions (mapped classes, default `0.55` threshold) by how well the human readers agreed turned up a pattern I didn't expect to be quite this sharp:

| Stratum | n | TP | FN | FNR | TN | FP | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| All scans | 15,000 | 2,484 | 1,359 | 35.4% | 9,368 | 1,789 | 16.0% |
| Unanimous normal | 10,478 | 0 | 0 | — | 8,901 | 1,577 | **15.1%** |
| Unanimous pathology | 669 | 351 | 171 | 32.8% | 116 | 31 | **21.1%** |
| Disagreement (split) | 3,853 | 2,133 | 1,188 | 35.8% | 351 | 181 | **34.0%** |

(If you're wondering why `unanimous_pathology` has TN and FP counts: some scans had 3/3 agreement solely on an unmapped class like `Aortic enlargement`, so under the 12 mapped classes their binary ground truth is negative.)

On unanimous normal scans, the model's false positive rate is 15.1%. On unanimous pathology scans (negative on the 12 mapped classes), it rises to 21.1%. On scans where radiologists themselves split, it jumps to **34.0%**, more than double the normal-scan baseline.

And even on the 522 unanimous pathology scans inside the 12 mapped classes, the uncalibrated model still missed 171 of them (32.8% FNR). A single headline FPR hides the fact that the errors pile up right where the clinical judgment is already hardest.

![AI false positive rate by radiologist agreement stratum and DICOM-vs-Kaggle-PNG windowing parity summary](../charts/03_stratum_fpr_and_windowing.png)

---

## 4. The Surprise Catch: Pixel r = 0.9999, Probability r = 0.7460

Before running the 15,000-scan pass on the `512×512` Kaggle PNG mirror, I did a sanity check comparing 50 of our native-resolution PhysioNet DICOM-to-PNG conversions (0.5–99.5% percentile windowing) against their matching Kaggle PNGs. Across 50 scans and 12 classes, that gave 600 image-by-class probability pairs.

The raw pixels looked practically identical:

- Pixel correlation: min `0.9554`, median `0.9999`, max `1.0000` (zero inverted scans)

I almost moved on after seeing `0.9999`. Good thing I ran the model on both sets anyway.

- Model probability correlation: **Pearson r = 0.7460**
- Mean absolute probability error: **MAE = 0.1068**
- Largest single probability swing: **max |Δ| = 0.5041** (`705ac59fb5`, `Fibrosis`: `0.0097` on the DICOM conversion vs. `0.5138` on the Kaggle PNG)

Why does a `0.9999` pixel correlation turn into a `0.50` probability shift? Windowing and brightness. Percentile clipping changes contrast and mean intensity monotonically, so Pearson pixel correlation stays pinned near 1.0 even while the actual input distribution shifts noticeably.

Two concrete examples from the overlapping 50 scans:

- `fa7b469e` (square `3072×3072`, so aspect-ratio cropping isn't the culprit): mean pixel intensity dropped from `188.0` to `132.0`. `Cardiomegaly` moved from `0.5066` (DICOM) to `0.1070` (Kaggle PNG), a `0.3996` drop, and `Pleural_Thickening` swung by `0.4670` (`0.0357` vs. `0.5027`).
- `9eba0d10` (`2540×3072`): mean pixel intensity dropped from `180.5` to `118.0`. `Cardiomegaly` moved from `0.5013` (DICOM) to `0.1447` (Kaggle PNG), a `0.3566` drop.

I haven't re-run all 15,000 scans from uniformly windowed native DICOMs yet, so I want to be upfront about that: every 15,000-scan model number in this post comes from the `512×512` Kaggle PNG mirror. If you calibrate a threshold on one export pipeline and deploy on another, your calibration can silently drift by 0.10+ on average without throwing a single error.

---

## 5. Dogfooding Cynaps Caught a Real Bug

The last piece was running a stratified 50-scan subset (20 unanimous normal, 15 unanimous pathology, 15 split) into Cynaps itself (`Project #837`) through `cynaps-sdk` and our REST APIs. That came out to 150 real radiologist reads across 15 distinct `rad_id`s and 204 native-resolution bounding boxes, with zero out-of-bounds boxes.

The first time I compared our API's Fleiss' κ against my independent CSV calculation, they didn't match. The API reported **0.7185**, while the CSV script reported **0.6636**.

Turns out our auto-consolidation workflow creates a 4th synthetic annotation row marked `ground_truth=True`, and the metrics engine was counting that synthesized consensus row as if it were a 4th human reader. Of course agreement looked inflated.

Once I filtered to `ground_truth=False`, everything lined up exactly:

- Overall exact-signature Fleiss' κ: API **0.6636** == local CSV **0.6636**
- Macro per-class κ (16 classes present in the 50-scan subset): API **0.4631** == local CSV **0.4631**
- Canonical SHA-256 manifest digest (over compact sorted-keys JSON excluding `seal`):
  `8f400a0720b8fd9fb54d907e00dfd68088a286d7fa2ffed71551ac5b1c72bcfc`

Finding that bug was honestly the most useful part of the whole exercise for me. You don't catch silent metric inflation until you cross-check your own API against a dumb standalone script on real data.

---

## Limitations & What I Would Not Claim From This

- **Retrospective public data.** Cynaps did not recruit, pay, or manage the `VinDr-CXR` radiologists. This tests our math, ingestion, consensus, and audit trail on real labels, not a prospective clinical workflow.
- **Not a clinical model evaluation.** `TorchXRayVision DenseNet-121` is an open-source research model, not FDA-cleared software. The thresholds here are illustrative diagnostics on `VinDr-CXR`, not deployment recommendations.
- **PNG mirror caveat.** All 15,000 model predictions came from the `512×512` Kaggle PNG mirror. Because of the windowing drift in Section 4, exact per-case probabilities would shift on native DICOM exports.
- **Rare-class sample sizes.** `Edema` had only 1 majority-positive scan and was excluded from model conclusions. `Emphysema` had 14. Treat small-`n` metrics skeptically.
- **No raw images published.** Out of respect for the PhysioNet `VinDr-CXR` Data Use Agreement, zero chest X-rays are displayed here.

---

## Citation & Reproducibility

- **Dataset:** Nguyen, H. Q., et al. (2022). *VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations.* *Scientific Data*, 9(1), 429.
- **Benchmark artifacts in the repo:** `outputs/population_stats.json` (15,000-scan Fleiss' κ), `outputs/benchmark_15k_analysis.json` (15,000-scan AUROC, Youden calibration, and DICOM-vs-PNG parity), and `scripts/vindr_cxr_benchmark.py`.
