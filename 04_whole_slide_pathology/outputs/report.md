# Cynaps whole-slide robustness benchmark V2

## Status

Executed frozen-model inference on **10 whole-slide images**. All selected pilot inputs evaluated.

## Design

Native 224 × 224 level-zero regions are drawn from tissue-positive slide thumbnails, then checked for at least 55% tissue. CAMELYON16 also supplies lesion-enriched regions using its polygon annotations. Only independently sampled regions contribute to slide scores and repeated-bag summaries. The model is the published MONAI ResNet18 metastasis detector, frozen at its original weights and intensity scaling.

Conditions pair the same region across H/E perturbation, blur (sigma 1.25), 224→112→224 bilinear resampling, JPEG quality 50, and a centered 448→224 field-of-view shift. The last condition changes tissue coverage and is excluded from labelled local tile comparisons. True scanner changes and serial section differences are outside this experiment.

Slide scores use deterministic max and top-10% mean pooling of sampled patch scores. Repeated bags draw 30 fixed half-size subsets; their max-score range describes sampling instability. This is an exploratory multiple-instance pooling baseline, with no trained CLAM/ABMIL head. TCGA-LUAD is out-of-domain for the lymph-node metastasis classifier; scores are only used for paired stability and embedding drift.

## Acquired slide manifest

| Dataset | Slide | Site | Label | Native dimensions | MPP | Tiles |
|---|---|---|---|---:|---:|---:|
| CAMELYON16 | test_119 | 0 | 0 | 98816 × 199168 | N/A | 64 |
| CAMELYON16 | test_013 | 0 | 1 | 96768 × 221184 | N/A | 80 |
| CAMELYON16 | test_062 | 1 | 0 | 135168 × 28672 | N/A | 64 |
| CAMELYON16 | test_065 | 1 | 1 | 77824 × 53760 | N/A | 80 |
| TCGA-LUAD | TCGA-55-8204-01Z-00-DX1 | N/A | N/A | 42206 × 18505 | 0.252 | 64 |
| TCGA-LUAD | TCGA-55-8505-01Z-00-DX1 | N/A | N/A | 42206 × 31690 | 0.252 | 64 |
| TCGA-LUAD | TCGA-99-7458-01Z-00-DX1 | N/A | N/A | 21103 × 39885 | 0.252 | 64 |
| TCGA-LUAD | TCGA-55-A48X-01Z-00-DX1 | N/A | N/A | 30695 × 21707 | 0.252 | 64 |
| TCGA-LUAD | TCGA-55-6987-01Z-00-DX1 | N/A | N/A | 28777 × 24731 | 0.252 | 64 |
| TCGA-LUAD | TCGA-55-8089-01Z-00-DX1 | N/A | N/A | 19184 × 21609 | 0.252 | 64 |

## CAMELYON16 paired stability

The largest mean absolute paired detector-score change was **0.031** under double_field, with **3.9%** of uniformly sampled patches changing by more than 0.20.

| Condition | Mean absolute score change | Fraction >0.20 | Mean feature cosine | Mean bag max range |
|---|---:|---:|---:|---:|
| baseline | 0.000 | 0.000 | 1.000 | 0.088 |
| hematoxylin_low | 0.007 | 0.000 | 0.972 | 0.131 |
| hematoxylin_high | 0.006 | 0.000 | 0.981 | 0.140 |
| eosin_low | 0.006 | 0.000 | 0.982 | 0.080 |
| eosin_high | 0.005 | 0.000 | 0.989 | 0.115 |
| blur | 0.013 | 0.012 | 0.903 | 0.199 |
| half_resolution | 0.013 | 0.008 | 0.907 | 0.169 |
| jpeg50 | 0.011 | 0.012 | 0.951 | 0.109 |
| double_field | 0.031 | 0.039 | 0.741 | 0.492 |

**Labelled local tile results (uniform + lesion-enriched sample)**

| Condition | Eligible tiles | Positive tiles | Accuracy | AUC | Tumor-tile Dice | Sampled-slide AUC |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 288 | 32 | 0.993 | 0.989 | 0.968 | 0.750 |
| hematoxylin_low | 288 | 32 | 0.983 | 0.988 | 0.915 | 1.000 |
| hematoxylin_high | 288 | 32 | 0.990 | 0.994 | 0.951 | 1.000 |
| eosin_low | 288 | 32 | 0.990 | 0.990 | 0.951 | 1.000 |
| eosin_high | 288 | 32 | 0.993 | 0.991 | 0.968 | 0.750 |
| blur | 288 | 32 | 0.955 | 0.975 | 0.745 | 1.000 |
| half_resolution | 288 | 32 | 0.955 | 0.977 | 0.745 | 1.000 |
| jpeg50 | 288 | 32 | 0.927 | 0.963 | 0.512 | 0.500 |

Tumor-tile Dice is binary agreement on sampled tile locations, using a 50% tumor-coverage label threshold and 0.5 score threshold. Mixed tiles with nonzero tumor coverage below 50% are excluded. It is a coarse tumor-map metric, not pixel-level contour segmentation. Sampled-slide AUC is descriptive only with this small site/class-balanced cohort.

**Sampling sensitivity:** Baseline local tile AUC was 0.989, whereas the independently sampled slide max-score AUC was 0.750. 2 of 2 positive slides had sampled maximum score below 0.5. The 0.5 value is illustrative and is not a validated slide classification cutoff. Lesion-enriched tiles are excluded from slide pooling; sparse focal lesions can be missed by a 64-region sample.

## TCGA-LUAD paired stability

The largest mean absolute paired detector-score change was **0.213** under double_field, with **33.1%** of uniformly sampled patches changing by more than 0.20.

| Condition | Mean absolute score change | Fraction >0.20 | Mean feature cosine | Mean bag max range |
|---|---:|---:|---:|---:|
| baseline | 0.000 | 0.000 | 1.000 | 0.143 |
| hematoxylin_low | 0.044 | 0.036 | 0.977 | 0.157 |
| hematoxylin_high | 0.036 | 0.029 | 0.985 | 0.189 |
| eosin_low | 0.041 | 0.042 | 0.982 | 0.187 |
| eosin_high | 0.031 | 0.005 | 0.989 | 0.122 |
| blur | 0.135 | 0.237 | 0.853 | 0.199 |
| half_resolution | 0.133 | 0.237 | 0.857 | 0.189 |
| jpeg50 | 0.196 | 0.318 | 0.905 | 0.393 |
| double_field | 0.213 | 0.331 | 0.776 | 0.281 |

## Nuclei instance-mask stability (StarDist)

No independent nuclei ground truth was supplied for these whole slides. Dice and instance F1 compare shifted model masks with the same model's baseline mask; high agreement can coexist with inaccurate masks.

### CAMELYON16

| Condition | Patches | Mean consistency Dice | Mean instance consistency F1 | Mean absolute nucleus-count change |
|---|---:|---:|---:|---:|
| baseline | 16 | 1.000 | 1.000 | 0.000 |
| hematoxylin_low | 16 | 0.968 | 0.982 | 1.125 |
| hematoxylin_high | 16 | 0.979 | 0.992 | 0.625 |
| eosin_low | 16 | 0.992 | 0.996 | 0.312 |
| eosin_high | 16 | 0.993 | 0.998 | 0.188 |
| blur | 16 | 0.946 | 0.970 | 1.125 |
| half_resolution | 16 | 0.947 | 0.969 | 1.125 |
| jpeg50 | 16 | 0.941 | 0.969 | 1.500 |

### TCGA-LUAD

| Condition | Patches | Mean consistency Dice | Mean instance consistency F1 | Mean absolute nucleus-count change |
|---|---:|---:|---:|---:|
| baseline | 24 | 1.000 | 1.000 | 0.000 |
| hematoxylin_low | 24 | 0.951 | 0.963 | 0.792 |
| hematoxylin_high | 24 | 0.969 | 0.983 | 0.333 |
| eosin_low | 24 | 0.971 | 0.970 | 0.333 |
| eosin_high | 24 | 0.985 | 0.989 | 0.208 |
| blur | 24 | 0.910 | 0.937 | 0.792 |
| half_resolution | 24 | 0.911 | 0.941 | 0.708 |
| jpeg50 | 24 | 0.904 | 0.948 | 0.708 |


## Representative score failures

Largest paired per-region score changes on each slide (illustrative, not random examples).

**TCGA-99-7458-01Z-00-DX1 · double_field · absolute score change 0.994**

![Paired example](TCGA-99-7458-01Z-00-DX1\failure_1.png)

**test_013 · double_field · absolute score change 0.994**

![Paired example](test_013\failure_1.png)

**test_013 · double_field · absolute score change 0.993**

![Paired example](test_013\failure_2.png)

**test_013 · double_field · absolute score change 0.993**

![Paired example](test_013\failure_3.png)

**test_065 · double_field · absolute score change 0.988**

![Paired example](test_065\failure_1.png)

**test_065 · double_field · absolute score change 0.985**

![Paired example](test_065\failure_2.png)

**TCGA-55-8505-01Z-00-DX1 · double_field · absolute score change 0.985**

![Paired example](TCGA-55-8505-01Z-00-DX1\failure_1.png)

**test_065 · double_field · absolute score change 0.984**

![Paired example](test_065\failure_3.png)

## Interpretation and limitations

- The comparison measures the same frozen model across different tissues and data domains; differences may reflect domain shift, slide properties, sampling and underlying morphology rather than a particular scanner or cause.
- The CAMELYON16 pilot uses the smallest available test slide within each site/class stratum to cap cost; TCGA-LUAD selects six distinct cases from small diagnostic SVS files. Size-based selection may bias the results.
- No claim of clinical validation is supported. Slide and region counts are not independent patient counts; the CAMELYON16 inference subset is limited, and no calibrated threshold is claimed.
- Synthetic shifts and sampled bags do not substitute for same-block adjacent cut data. TCGA-LUAD has no metastasis reference label suitable for this model, so no accuracy, AUC or ground-truth segmentation score is reported for it.
- A trained MIL aggregator and independently validated pathology foundation-model comparison require an appropriately licensed checkpoint and dataset-specific evaluation protocol.

## Reproducibility

Seed: 42; requested uniform regions per slide: 64; MONAI weights SHA256: 5a0d9b9e714e18a90c1f7f7d9c7e47f807c59f9f8c681b84865fae208fcbb4d6. The JSON and CSV include exact slide, region, model, condition and score information.

Sources: [CAMELYON16](https://camelyon16.grand-challenge.org/Data/), [AWS Open Data](https://registry.opendata.aws/camelyon/), [NCI GDC](https://portal.gdc.cancer.gov/projects/TCGA-LUAD), [MONAI model](https://huggingface.co/MONAI/pathology_tumor_detection), [StarDist](https://github.com/stardist/stardist).
