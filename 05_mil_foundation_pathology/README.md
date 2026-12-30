# Whole-slide pathology V3: matched MIL heads and HistoEncoder variants

This study extends the V2 public pathology cohort with eight CAMELYON16 training slides and four additional CAMELYON16 test slides. A fixed 64-region tissue-constrained bag is used for each slide. All training, test and external evaluation bags are distinct; no region selection uses tumor annotations or test labels.

## Research design

- CAMELYON16 training: four macro-metastatic slides and four negative slides, two of each class per site, selected by smallest file size within strata.
- CAMELYON16 held-out test: eight slides, two of each class at each site, with official test labels. The four V2 test slides are retained and four additional test slides selected from the official catalog.
- TCGA-LUAD: six existing distinct V2 diagnostic slides, evaluated solely for out-of-domain paired stability.
- Frozen pathology representations: HistoEncoder XCiT small and medium, as converted to timm in the published 1aurent Hugging Face repositories under Apache-2.0. They are two variants from one prostate-histology pretraining family. No diagnostic calibration is implied.
- Gated ABMIL and binary CLAM-SB-style heads share the exact same frozen bag representations, topology aside from CLAM's class-specific instance classifiers, weak slide labels, training epochs, optimizer, seed, and evaluation protocol. CLAM's instance classification loss uses top/bottom attention-ranked regions. This is an independent implementation and freshly trained heads, not the official CLAM release weights.
- Seven conditions on all held-out/external slides: baseline, increased hematoxylin, increased eosin, blur, half resolution, JPEG 50, and doubled field of view. Training uses unmodified bags only. Fixed 30 half-size bag repetitions quantify sampling stability. The 0.20 score shift threshold is descriptive.

## Run from scratch

Use Python 3.13 and install requirements. The CUDA run used PyTorch 2.6.0+cu124 on an RTX 2050. For CPU use --device cpu. V2 scripts in the sibling folder are reused for tissue sampling and region transforms, with no changes to the prior study.

1. Recreate the exact cohort and retrieve the original ten public slides (or reuse V2 inputs):

       python acquire_cohort.py --manifest outputs/cohort.json --original-only

   Alternatively, restore just the selected catalog, then place ten already acquired V2 slides in the sibling V2 inputs directory.

       python acquire_cohort.py --manifest outputs/cohort.json --catalog-only

2. Retrieve 64 matched native tissue regions from the additional CAMELYON16 slides:

       python sparse_regions.py --train-tiles 64 --test-tiles 64

   The sparse reader downloads required tile byte ranges and verifies exact Content-Range, response lengths, stable S3 ETag, and SHA256 of downloaded segments and extracted regions. It cannot verify the complete WSI MD5 from a partial read. The ten existing complete V2 files have official MD5 verification. Published sparse metadata contains range digests; raw slide data and patch files are not distributed. The program can safely resume a failed sparse transfer.

3. Download the two pretrained safetensors checkpoints and their config.json files into the matching inputs directory:

   - inputs/xcit_small_12_p16_224.histoencoder/ from https://huggingface.co/1aurent/xcit_small_12_p16_224.histoencoder
   - inputs/xcit_medium_24_p16_224.histoencoder/ from https://huggingface.co/1aurent/xcit_medium_24_p16_224.histoencoder

4. Extract, fit and report:

       python extract.py --encoder small --train-tiles 64 --batch 16
       python extract.py --encoder medium --train-tiles 64 --batch 8
       python evaluate_encoders.py
       python evaluate_mil.py
       python report.py
       python -m unittest -v test_v3

The extraction process caches completed embedding bags with configuration and SHA256. The same coordinates are checked across encoders. Training and all predictions use cached embeddings and execute on CPU; frozen feature extraction can use GPU. All perturbation results are measured on exactly the same held-out slide regions.

## Archived evidence

The published outputs directory contains the final detailed report, exact slide cohort, per-slide derived feature bags, pretrained weight hashes, sparse acquisition provenance, measured encoder results, trained MIL head checkpoints, per-slide/per-seed predictions, and aggregate results. To rerun comparisons and training using archived features without downloading images or foundation weights:

    python evaluate_encoders.py --results outputs
    python evaluate_mil.py --results outputs
    python report.py --results outputs

The pilot is small and relies on sparse WSI sampling, selected slide sizes and one foundation-model family. Seed variability is reported separately from test-set uncertainty. This study uses publicly available tissue data, without CAIB data or adjacent tissue sections. It does not claim clinical accuracy, calibration or replicated official CLAM results.

Sources: [CLAM](https://github.com/mahmoodlab/CLAM), [ABMIL](https://github.com/AMLab-Amsterdam/AttentionDeepMIL), [HistoEncoder](https://arxiv.org/abs/2411.11458), [CAMELYON16](https://camelyon16.grand-challenge.org/Data/), [GDC TCGA-LUAD](https://portal.gdc.cancer.gov/projects/TCGA-LUAD).

### Technical report

[Five-page PDF brief](outputs/Cynaps_MIL_Foundation_Benchmark_V3.pdf) and [detailed Markdown report](outputs/report.md). Verify the archive without rerunning inference:

    python verify_results.py --results outputs

The PDF can be regenerated using PyMuPDF (python pdf_report.py --results outputs).
