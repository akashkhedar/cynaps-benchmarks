# Cynaps whole-slide MIL and foundation-model benchmark V3

## Research question

Do frozen pathology representations and weakly supervised MIL aggregators react differently to stain changes, resampling, field-of-view variation and bag sampling? This public-data study is inspired by the question of adjacent-section prediction stability, but it does not contain paired serial sections.

## Foundation-model comparison

HistoEncoder small (XCiT-S12, 384 features) and medium (XCiT-M24, 512 features) are frozen pretrained prostate-histology encoders. Both are the same model family, evaluated here on lymph-node and lung tissue. The benchmark compares spatially matched native 224px regions using each encoder's specified ImageNet-channel preprocessing.

Shared non-training slides in the current run: **14**. The embedding metrics quantify representation drift and same-region retrieval (nearest baseline region within the same slide). They do not establish diagnostic accuracy.

### HistoEncoder small (384 features)

Checkpoint SHA256: 028ff500e8bfa1f1e71ce32fd055b48e7913b64d2b721ac2f77fec2fb8339a9f

**CAMELYON16**

| Condition | Slides | Regions | Mean cosine | Same-region retrieval | Bag mean cosine |
|---|---:|---:|---:|---:|---:|
| baseline | 8 | 512 | 1.000 | 100.0% | 1.000 |
| hematoxylin_high | 8 | 512 | 0.986 | 100.0% | 0.990 |
| eosin_high | 8 | 512 | 0.993 | 100.0% | 0.995 |
| blur | 8 | 512 | 0.951 | 99.0% | 0.971 |
| half_resolution | 8 | 512 | 0.951 | 98.0% | 0.971 |
| jpeg50 | 8 | 512 | 0.964 | 100.0% | 0.980 |
| double_field | 8 | 512 | 0.811 | 46.1% | 0.880 |

Lowest mean cosine: **0.811** under double_field.

**TCGA-LUAD**

| Condition | Slides | Regions | Mean cosine | Same-region retrieval | Bag mean cosine |
|---|---:|---:|---:|---:|---:|
| baseline | 6 | 384 | 1.000 | 100.0% | 1.000 |
| hematoxylin_high | 6 | 384 | 0.984 | 100.0% | 0.987 |
| eosin_high | 6 | 384 | 0.990 | 100.0% | 0.993 |
| blur | 6 | 384 | 0.897 | 98.2% | 0.923 |
| half_resolution | 6 | 384 | 0.895 | 98.7% | 0.921 |
| jpeg50 | 6 | 384 | 0.884 | 98.4% | 0.909 |
| double_field | 6 | 384 | 0.780 | 46.9% | 0.875 |

Lowest mean cosine: **0.780** under double_field.

### HistoEncoder medium (512 features)

Checkpoint SHA256: f042bf11740737fa38161ad2c027a67bc6688d8f3d2aea2f3c1a2f8fad24f5c1

**CAMELYON16**

| Condition | Slides | Regions | Mean cosine | Same-region retrieval | Bag mean cosine |
|---|---:|---:|---:|---:|---:|
| baseline | 8 | 512 | 1.000 | 100.0% | 1.000 |
| hematoxylin_high | 8 | 512 | 0.986 | 100.0% | 0.990 |
| eosin_high | 8 | 512 | 0.990 | 100.0% | 0.992 |
| blur | 8 | 512 | 0.943 | 98.8% | 0.966 |
| half_resolution | 8 | 512 | 0.951 | 99.2% | 0.973 |
| jpeg50 | 8 | 512 | 0.960 | 99.0% | 0.975 |
| double_field | 8 | 512 | 0.858 | 49.8% | 0.926 |

Lowest mean cosine: **0.858** under double_field.

**TCGA-LUAD**

| Condition | Slides | Regions | Mean cosine | Same-region retrieval | Bag mean cosine |
|---|---:|---:|---:|---:|---:|
| baseline | 6 | 384 | 1.000 | 100.0% | 1.000 |
| hematoxylin_high | 6 | 384 | 0.984 | 100.0% | 0.987 |
| eosin_high | 6 | 384 | 0.990 | 100.0% | 0.993 |
| blur | 6 | 384 | 0.875 | 96.4% | 0.904 |
| half_resolution | 6 | 384 | 0.882 | 96.9% | 0.909 |
| jpeg50 | 6 | 384 | 0.880 | 93.8% | 0.900 |
| double_field | 6 | 384 | 0.813 | 53.1% | 0.905 |

Lowest mean cosine: **0.813** under double_field.

## CLAM-SB versus ABMIL

Train: **8** separate CAMELYON16 training slides. Test: **8** CAMELYON16 held-out slides. External probing: **6** TCGA-LUAD slides. Pending acquisition/feature passes: none.

Both heads are freshly trained, compact binary implementations. ABMIL uses gated attention pooling; CLAM-SB adds class-specific top/bottom attention-ranked instance clustering loss (0.7 bag + 0.3 instance loss). Shared frozen feature bags, fixed training budget, identical seeds and optimizer are used. Training uses weak slide labels and baseline native regions, with no tumor polygon sampling. Held-out labels are used only for evaluation. No model selection or threshold fitting is performed on test slides.

Seeds: [42, 43, 44]; epochs: 35. Seed ranges measure run-to-run variation, not confidence intervals. The same pretrained encoder feeds both aggregators.

### Baseline diagnostic separation (CAMELYON16 only)

| Encoder | MIL head | Mean holdout AUC | Seed AUC range | Mean balanced accuracy |
|---|---|---:|---:|---:|
| medium | ABMIL | 0.625 | 0.625–0.625 | 0.667 |
| medium | CLAM-SB | 0.729 | 0.688–0.750 | 0.625 |
| small | ABMIL | 0.771 | 0.688–0.875 | 0.500 |
| small | CLAM-SB | 0.833 | 0.688–0.938 | 0.542 |

### Accuracy and sampling stability

| Encoder | ABMIL baseline AUC | CLAM-SB baseline AUC | ABMIL half-bag range | CLAM-SB half-bag range |
|---|---:|---:|---:|---:|
| medium | 0.625 | 0.729 | 0.050 | 0.062 |
| small | 0.771 | 0.833 | 0.034 | 0.043 |

The completed run shows higher mean held-out AUC for CLAM-SB with both encoders, alongside lower baseline half-bag score range for ABMIL with both. This is consistent with a potential tradeoff between discrimination and sampling stability, within this small cohort. The seed ranges overlap and the study does not compare actual adjacent sections. Neither model is established as clinically superior.

### medium paired MIL score stability

| Dataset | MIL head | Condition | Absolute score delta | Share >0.20 | Half-bag range | Attention top-8 overlap |
|---|---|---|---:|---:|---:|---:|
| test | ABMIL | baseline | 0.000 | 0.0% | 0.050 | 1.000 |
| test | ABMIL | hematoxylin_high | 0.031 | 0.0% | 0.048 | 0.865 |
| test | ABMIL | eosin_high | 0.027 | 0.0% | 0.047 | 0.853 |
| test | ABMIL | blur | 0.060 | 0.0% | 0.041 | 0.599 |
| test | ABMIL | half_resolution | 0.051 | 0.0% | 0.043 | 0.598 |
| test | ABMIL | jpeg50 | 0.028 | 0.0% | 0.052 | 0.700 |
| test | ABMIL | double_field | 0.045 | 0.0% | 0.051 | 0.582 |
| external_unlabelled | ABMIL | baseline | 0.000 | 0.0% | 0.030 | 1.000 |
| external_unlabelled | ABMIL | hematoxylin_high | 0.031 | 0.0% | 0.030 | 0.742 |
| external_unlabelled | ABMIL | eosin_high | 0.018 | 0.0% | 0.029 | 0.802 |
| external_unlabelled | ABMIL | blur | 0.043 | 0.0% | 0.029 | 0.376 |
| external_unlabelled | ABMIL | half_resolution | 0.033 | 0.0% | 0.030 | 0.389 |
| external_unlabelled | ABMIL | jpeg50 | 0.017 | 0.0% | 0.032 | 0.530 |
| external_unlabelled | ABMIL | double_field | 0.013 | 0.0% | 0.031 | 0.361 |
| test | CLAM-SB | baseline | 0.000 | 0.0% | 0.062 | 1.000 |
| test | CLAM-SB | hematoxylin_high | 0.029 | 0.0% | 0.059 | 0.835 |
| test | CLAM-SB | eosin_high | 0.030 | 0.0% | 0.061 | 0.825 |
| test | CLAM-SB | blur | 0.070 | 0.0% | 0.052 | 0.663 |
| test | CLAM-SB | half_resolution | 0.059 | 0.0% | 0.053 | 0.669 |
| test | CLAM-SB | jpeg50 | 0.033 | 0.0% | 0.063 | 0.638 |
| test | CLAM-SB | double_field | 0.045 | 0.0% | 0.066 | 0.520 |
| external_unlabelled | CLAM-SB | baseline | 0.000 | 0.0% | 0.033 | 1.000 |
| external_unlabelled | CLAM-SB | hematoxylin_high | 0.031 | 0.0% | 0.032 | 0.835 |
| external_unlabelled | CLAM-SB | eosin_high | 0.020 | 0.0% | 0.032 | 0.780 |
| external_unlabelled | CLAM-SB | blur | 0.047 | 0.0% | 0.030 | 0.421 |
| external_unlabelled | CLAM-SB | half_resolution | 0.036 | 0.0% | 0.031 | 0.384 |
| external_unlabelled | CLAM-SB | jpeg50 | 0.017 | 0.0% | 0.034 | 0.522 |
| external_unlabelled | CLAM-SB | double_field | 0.021 | 0.0% | 0.035 | 0.355 |

### small paired MIL score stability

| Dataset | MIL head | Condition | Absolute score delta | Share >0.20 | Half-bag range | Attention top-8 overlap |
|---|---|---|---:|---:|---:|---:|
| test | ABMIL | baseline | 0.000 | 0.0% | 0.034 | 1.000 |
| test | ABMIL | hematoxylin_high | 0.008 | 0.0% | 0.035 | 0.869 |
| test | ABMIL | eosin_high | 0.007 | 0.0% | 0.032 | 0.869 |
| test | ABMIL | blur | 0.013 | 0.0% | 0.038 | 0.673 |
| test | ABMIL | half_resolution | 0.014 | 0.0% | 0.038 | 0.658 |
| test | ABMIL | jpeg50 | 0.014 | 0.0% | 0.037 | 0.749 |
| test | ABMIL | double_field | 0.028 | 0.0% | 0.027 | 0.438 |
| external_unlabelled | ABMIL | baseline | 0.000 | 0.0% | 0.029 | 1.000 |
| external_unlabelled | ABMIL | hematoxylin_high | 0.019 | 0.0% | 0.030 | 0.819 |
| external_unlabelled | ABMIL | eosin_high | 0.009 | 0.0% | 0.028 | 0.841 |
| external_unlabelled | ABMIL | blur | 0.023 | 0.0% | 0.028 | 0.552 |
| external_unlabelled | ABMIL | half_resolution | 0.023 | 0.0% | 0.028 | 0.566 |
| external_unlabelled | ABMIL | jpeg50 | 0.019 | 0.0% | 0.030 | 0.574 |
| external_unlabelled | ABMIL | double_field | 0.057 | 0.0% | 0.023 | 0.276 |
| test | CLAM-SB | baseline | 0.000 | 0.0% | 0.043 | 1.000 |
| test | CLAM-SB | hematoxylin_high | 0.005 | 0.0% | 0.044 | 0.909 |
| test | CLAM-SB | eosin_high | 0.007 | 0.0% | 0.042 | 0.909 |
| test | CLAM-SB | blur | 0.016 | 0.0% | 0.044 | 0.748 |
| test | CLAM-SB | half_resolution | 0.016 | 0.0% | 0.045 | 0.755 |
| test | CLAM-SB | jpeg50 | 0.013 | 0.0% | 0.045 | 0.738 |
| test | CLAM-SB | double_field | 0.024 | 0.0% | 0.038 | 0.462 |
| external_unlabelled | CLAM-SB | baseline | 0.000 | 0.0% | 0.028 | 1.000 |
| external_unlabelled | CLAM-SB | hematoxylin_high | 0.014 | 0.0% | 0.028 | 0.869 |
| external_unlabelled | CLAM-SB | eosin_high | 0.007 | 0.0% | 0.027 | 0.904 |
| external_unlabelled | CLAM-SB | blur | 0.021 | 0.0% | 0.025 | 0.574 |
| external_unlabelled | CLAM-SB | half_resolution | 0.023 | 0.0% | 0.025 | 0.559 |
| external_unlabelled | CLAM-SB | jpeg50 | 0.013 | 0.0% | 0.028 | 0.598 |
| external_unlabelled | CLAM-SB | double_field | 0.036 | 0.0% | 0.022 | 0.295 |

TCGA-LUAD outputs are out-of-domain scores for a lymph-node metastasis task, used only for stability probing; no diagnosis accuracy is reported.

## Method and limitations

- All slides are selected from official public CAMELYON16 and GDC TCGA-LUAD records. New training and holdout slides are disjoint by original slide ID. CAMELYON16 training positives are macro-metastatic to reduce missed lesions in sparse bags. Samples are size-selected within site/class strata, introducing selection bias.
- The native-region sample is not an exhaustive WSI scan. Whole-file downloads are verified against published MD5 where available; sparse S3 reads verify HTTP ranges and stable object ETag, recording SHA256 for each fetched range and extracted-region archive. Sparse reads do not verify the complete object MD5.
- Color perturbation, JPEG 50, Gaussian blur, half-resolution resampling and doubled field-of-view are synthetic stress tests. Field-of-view changes include genuinely different tissue content. Actual adjacent sections, scanner variation and patient-level generalization require further study.
- Attention overlap compares the top eight tile locations. It is not proof that an attention map identifies tumor tissue. No clinically validated classification cutoff or calibrated probability is claimed.
- Cohorts are small and the two foundation models are variants of one prostate-specific pretraining family; this does not establish superiority across the wider pathology model ecosystem.

## Sources

- [CLAM official implementation](https://github.com/mahmoodlab/CLAM) and [ABMIL reference implementation](https://github.com/AMLab-Amsterdam/AttentionDeepMIL).
- [HistoEncoder paper](https://arxiv.org/abs/2411.11458), [small checkpoint](https://huggingface.co/1aurent/xcit_small_12_p16_224.histoencoder), [medium checkpoint](https://huggingface.co/1aurent/xcit_medium_24_p16_224.histoencoder).
- [CAMELYON16](https://camelyon16.grand-challenge.org/Data/), [AWS registry](https://registry.opendata.aws/camelyon/), [TCGA-LUAD](https://portal.gdc.cancer.gov/projects/TCGA-LUAD).
