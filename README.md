# Cynaps Benchmarks

Independent retrospective evaluation of AI models using public multi-reader and multi-rater datasets.

| Study | Dataset | Main finding | Report |
| --- | --- | --- | --- |
| Chest X-ray AI | VinDr-CXR, 15,000 scans and three independent reads per scan | Matched preprocessing paths yielded probability correlation 0.746 across 600 pairs despite near-identical pixel correlation. | [Read the audit](01_vindr_cxr/docs/vindr_cxr_multi_reader_audit.md) |
| Speech AI | speechocean762, 5,000 clips with five independent expert ratings | 257 of 2,116 exact transcripts failed at least one expert quality threshold; 57 of 430 initially exact transcripts regressed after simulated telephony. | [Read the audit](02_speechocean762/docs/speechocean762_voice_eval_audit.md) |
| Digital pathology | PathMNIST (7,180 test patches), NuInsSeg (31 organ-balanced patches) | Half-resolution resampling reduced classification accuracy from 91.27% to 39.86%; nuclei segmentation showed task-specific shifts. | [Read the technical report](03_digital_pathology/docs/Cynaps_Digital_Pathology_Robustness_Benchmark.pdf) |
| Whole-slide pathology V2 | CAMELYON16 (4 slides), TCGA-LUAD (6 slides) | 672 matched regions; annotated local AUC 0.989 vs independently sampled slide AUC 0.750; TCGA-LUAD scores were more variable under JPEG. | [Read the V2 study](04_whole_slide_pathology/outputs/Cynaps_Whole_Slide_Pathology_V2.pdf) |
| MIL and pathology foundation V3 | CAMELYON16 (8 train / 8 holdout), TCGA-LUAD (6 external) | Matched ABMIL and CLAM-SB heads on two frozen HistoEncoder variants; CLAM has higher mean AUC, ABMIL lower baseline bag variability in this small cohort. | [Read the V3 study](05_mil_foundation_pathology/outputs/Cynaps_MIL_Foundation_Benchmark_V3.pdf) |

For digital pathology, [regenerate the report from archived results](#3-digital-pathology) without model or dataset downloads, or use its separate Python 3.11 environment for fresh inference.

## Chest X-ray and speech setup

For studies 1 and 2, use Python 3.11–3.13. The analysis environment was verified with Python 3.13.5.

```bash
python -m venv .venv
# Activate .venv (Windows PowerShell: .venv\Scripts\Activate.ps1; macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

Run the chest X-ray and speech commands below from the repository root. Input data and locally generated outputs belong in `data/` and `runs/`, both ignored by Git.

## 1. VinDr-CXR

Obtain the training annotations and DICOM files directly from [PhysioNet VinDr-CXR v1.0.0](https://physionet.org/content/vindr-cxr/1.0.0/) after completing its access requirements. Obtain the 512px PNG training mirror from [VinBigData Chest X-ray resized PNG](https://www.kaggle.com/datasets/xhlulu/vinbigdata-chest-xray-resized-png-512x512) subject to its terms. Place the official **multi-reader** annotations CSV at `data/vindr_cxr/annotations_train.csv` and PNGs in `data/vindr_cxr/kaggle_pngs/`. A consolidated single-label CSV is unsuitable.

```bash
python 01_vindr_cxr/scripts/vindr_cxr_benchmark.py analyze --csv data/vindr_cxr/annotations_train.csv --out runs/vindr_cxr/population_stats.json
python 01_vindr_cxr/scripts/vindr_cxr_benchmark.py curate --csv data/vindr_cxr/annotations_train.csv --count 50 --seed 42 --include-missing-images --out runs/vindr_cxr/manifest.json
python 01_vindr_cxr/scripts/vindr_cxr_benchmark.py download-physionet --manifest runs/vindr_cxr/manifest.json --out-dir data/vindr_cxr/dicoms --convert-dicom --png-out-dir data/vindr_cxr/native_pngs --update-manifest
```

The deterministic manifest uses 40% unanimous normal, 30% unanimous pathology and 30% reader disagreement. Credentials are prompted locally or supplied via the documented environment variables.

Install optional inference requirements:

```bash
python -m pip install -r requirements-inference.txt
python 01_vindr_cxr/scripts/vindr_cxr_benchmark.py predict --csv data/vindr_cxr/annotations_train.csv --images-dir data/vindr_cxr/kaggle_pngs --out runs/vindr_cxr/predictions_15k.json
python 01_vindr_cxr/scripts/vindr_cxr_benchmark.py predict --manifest runs/vindr_cxr/manifest.json --images-dir data/vindr_cxr/native_pngs --out runs/vindr_cxr/predictions_50.json
python 01_vindr_cxr/scripts/pixel_parity.py --manifest runs/vindr_cxr/manifest.json --native data/vindr_cxr/native_pngs --mirror data/vindr_cxr/kaggle_pngs --out runs/vindr_cxr/pixel_parity.json
python 01_vindr_cxr/scripts/analyze_15k.py --csv data/vindr_cxr/annotations_train.csv --predictions-15k runs/vindr_cxr/predictions_15k.json --predictions-50 runs/vindr_cxr/predictions_50.json --out runs/vindr_cxr/benchmark_15k_analysis.json
python 01_vindr_cxr/scripts/generate_cxr_charts.py --data-dir runs/vindr_cxr --out-dir runs/vindr_cxr/charts
```

The baseline is TorchXRayVision DenseNet-121 (`densenet121-res224-all`), using 224px center crop/resizing and a 0.55 default threshold. Youden thresholds are fitted on the same evaluation set and are exploratory. Fresh inference can vary with model/runtime versions.

The original publication figures are archived in `charts/`. The new chart generator redraws the aggregate statistics in a simpler format. The reconstructed pixel comparison uses Pillow bicubic resizing and reproduces the reported median Pearson correlation of 0.9999. The proprietary Cynaps audit API results are historical observations outside this standalone release.

## 2. SpeechOcean762

Get raw data and independent expert scores from [OpenSLR 101](https://www.openslr.org/101/) and parquet train/test splits from [jimbozhang/speechocean762](https://huggingface.co/datasets/jimbozhang/speechocean762). Place `scores-detail.json`, `train-00000-of-00001.parquet` and `test-00000-of-00001.parquet` in `data/speechocean762/`.

```bash
python 02_speechocean762/scripts/speech_benchmark.py analyze-slr101 --data-dir data/speechocean762 --out runs/speech/slr101_rater_stats.json
python 02_speechocean762/scripts/speech_model_eval.py eval-slr101 --data-dir data/speechocean762 --model openai/whisper-small.en --telephony-n 1000 --out runs/speech/slr101_whisper_eval.json
python 02_speechocean762/scripts/score_predictions.py --predictions runs/speech/slr101_whisper_eval.json --out runs/speech/slr101_benchmark_analysis.json
python 02_speechocean762/scripts/generate_speech_charts.py --data-dir runs/speech --out-dir runs/speech/charts
```

The 1,000 paired utterances are the first 1,000 in the train-then-test parquet iteration. The 8 kHz G.711 simulation uses resampling and μ-law quantization with reconstruction at 16 kHz. It is a codec simulation, not a live phone network. Fair WER/CER lowercases, removes punctuation, expands digit tokens, and computes per-utterance error rates. The non-digit subset excludes digit words in the reference and numerals in all transcripts.

### Reproduce the archived speech statistics without model downloads

```bash
python 02_speechocean762/scripts/score_predictions.py --predictions 02_speechocean762/outputs/slr101_whisper_eval.json --out runs/speech_verified.json
python 02_speechocean762/scripts/generate_speech_charts.py --out-dir runs/speech_charts
python 01_vindr_cxr/scripts/generate_cxr_charts.py --out-dir runs/cxr_charts
```

The included derived speech prediction rows retain reference and ASR transcript text, confidence, expert mean scores and binary age group solely for reproducible statistics from the public dataset. Utterance IDs, speaker IDs and exact ages are removed. Recreated speech plots omit individual example callouts.

## 3. Digital pathology

See the [reproducible pathology benchmark](03_digital_pathology/README.md) for the public datasets, frozen models, paired stress tests, archived measurements and setup instructions. Fresh inference uses a separate Python 3.11 environment; the root requirements above are for studies 1 and 2.

### Regenerate the archived pathology report without model or dataset downloads

From the repository root, run the following command using Python 3.11. The report script uses only the Python standard library, so no dependency installation is needed.

```bash
python 03_digital_pathology/report.py --classification 03_digital_pathology/outputs/classification_full --segmentation 03_digital_pathology/outputs/segmentation --output 03_digital_pathology/results/report.html
```

Open `03_digital_pathology/results/report.html` to view both archived task results and their embedded failure panels. The [technical PDF](03_digital_pathology/docs/Cynaps_Digital_Pathology_Robustness_Benchmark.pdf) is also available directly.

## Verification

The full 15,000-scan reader statistics, calibration/probability drift analysis with archived local predictions, 5,000-clip human-rater statistics, and fair speech scoring all reproduce the committed aggregate values exactly. The 50-image sample IDs and order were also reproduced via seed 42. Both model inference pipelines passed two-sample GPU smoke tests. Fresh full model inference was not rerun for this release.

For studies 1 and 2, run `python verify_results.py` to check the archived speech scoring and plot generation. The separate pathology report command above reads the archived pathology results. See [verification details](VERIFICATION.md).

## Data rights and citations

- Nguyen et al. (2022), *VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations*, Scientific Data 9, 429. [DOI](https://doi.org/10.1038/s41597-022-01498-w). Raw images, per-image medical prediction rows and reader manifests are excluded. Acquire inputs under the dataset provider's terms.
- Zhang et al. (2021), *speechocean762: An Open-Source Non-Native English Speech Corpus for Pronunciation Assessment*, Interspeech. [Paper](https://arxiv.org/abs/2104.01378). [OpenSLR 101](https://www.openslr.org/101/), CC BY 4.0. The released speech-derived scores and text are attributed to the source dataset and have been transformed as described above. No raw audio is included.
- Model references: [TorchXRayVision](https://github.com/mlmed/torchxrayvision), [Whisper small.en](https://huggingface.co/openai/whisper-small.en).

The chest X-ray and speech studies are retrospective audits of existing human annotations. Cynaps did not recruit these reviewers. Results describe research baselines on specific datasets and do not establish clinical or production performance.

[Cynaps](https://cynaps.xyz)


## 3. Digital pathology

See the [reproducible pathology benchmark](03_digital_pathology/README.md) for public datasets, frozen models, paired stress tests, archived measurements and setup instructions.

## 4. Whole-slide pathology V2

See the [whole-slide pathology benchmark](04_whole_slide_pathology/README.md) for public WSI sources, frozen model inference, paired preprocessing and bag sampling stability, nuclei consistency, and exact archived results.

## 5. MIL and pathology foundation models V3

See the [matched MIL and foundation encoder comparison](05_mil_foundation_pathology/README.md) for disjoint slide splits, paired evaluation, frozen features, trained ABMIL/CLAM-SB heads and reproducible archived outputs.
