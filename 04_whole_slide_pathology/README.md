# Cynaps whole-slide pathology benchmark V2

This pilot extends the 28 px PathMNIST / NuInsSeg benchmark to native whole-slide histology. It uses two public sources and a frozen pretrained detector, with a separate nuclei stability evaluation.

## Setup

Python 3.13 with PyTorch/Torchvision, NumPy, Pillow, tifffile, imagecodecs, scipy, scikit-image and requests. Use a separate Python 3.11 environment for TensorFlow 2.15 / StarDist, as in the V1 pathology benchmark. A GPU is optional; use --device cpu if necessary. Local runs are excluded from git.

    python -m pip install -r requirements.txt
    python fetch_catalog.py
    python acquire.py
    curl.exe -fL https://huggingface.co/MONAI/pathology_tumor_detection/resolve/main/models/model.pt -o inputs/monai_model.pt
    python benchmark.py --tiles 64 --device cpu --output results/full
    python report.py --results results/full

The deterministic pilot uses the smallest available CAMELYON16 test slide per site/class stratum (4 planned), and six distinct TCGA-LUAD diagnostic cases with SVS sizes between 20 and 120 MB. The GDC catalog is dynamic; run python acquire.py --manifest outputs/selected.json in the published repository to replicate the exact cohort. Full downloads are approximately 3.5 GB. Public CAMELYON16 and TCGA file sizes and MD5 hashes are checked before evaluation. The acquisition command resumes interrupted downloads.

To run the second, frozen pretrained model, use a Python 3.11 environment with the V1 StarDist stack (TensorFlow 2.15.1, StarDist 0.9.1, csbdeep 0.8.1, setuptools 80.9.0, NumPy 1.26.4, SciPy 1.13.1, Pillow 11.1.0, scikit-image 0.24.0). Download the official StarDist 2D versatile H&E model archive from https://github.com/stardist/stardist-models/releases/download/v0.1/python_2D_versatile_he.zip and extract its three files into a folder.

    python nuclei_stability.py --results results/full --model /path/to/stardist_he
    python report.py --results results/full

Run four local regression checks with python -m unittest -v test_v2.

## Scientific scope

The MONAI pretrained ResNet18 metastasis detector is used with 224 px native regions, original intensity normalization, and frozen weights. Sampling each slide from a pyramid thumbnail avoids loading entire multi-gigapixel slides. Fixed paired perturbations include four stain shifts, Gaussian blur, half-resolution down/up sampling, JPEG and a centered double field-of-view. The latter changes physical coverage; it is a magnification proxy, not a scanner calibration test. Objective magnification and MPP are recorded where available.

- CAMELYON16: official test slide label and tumor/exclusion polygons. Region labels use fully negative or >=50% tumor coverage; mixed regions are excluded. A coarse tumor-tile Dice is calculated over sampled tiles, not a pixelwise contour score. Additional lesion-enriched regions are used only for labelled local metrics and excluded from slide-level pooling.
- TCGA-LUAD: independent diagnostic slides for out-of-domain detector score and embedding stability. No metastasis accuracy or ground-truth nuclei score is meaningful on this dataset without matching labels.
- Slide-level: fixed max and top-10% mean pooling, 30 deterministic half-bag samples and max-score range. This is a multiple-instance pooling baseline; a trained CLAM or ABMIL head is a separate follow-on.
- Nuclei: StarDist consistency versus its own unmodified region mask, count change and IoU>0.5 instance consistency. Results are not ground-truth segmentation accuracy.

The research responds to the central question in Shubham Makwana's public NeurIPS ASCI poster, "Quantifying MIL Prediction Robustness and Instability in Histology Whole-Slide Images: Towards Responsible AI." This V2 measures synthetic perturbation and sampling effects. It does not claim to reproduce his adjacent tissue-section findings. CAIB access is separate and subject to its explicit noncommercial conditions and relevant approvals.

## Evidence

The per-slide JSON files persist completed tile runs; same configuration may resume safely. The top-level summary includes slide and model SHA256, coordinates, labels, paired metrics and failure panels. --allow-partial explicitly reports pending slides. The report describes the realized sample, and research results are exploratory.

Sources: [CAMELYON16 data](https://camelyon16.grand-challenge.org/Data/) ([AWS Open Data](https://registry.opendata.aws/camelyon/)); [NCI GDC TCGA-LUAD](https://portal.gdc.cancer.gov/projects/TCGA-LUAD); [MONAI pretrained model and inference recipe](https://huggingface.co/MONAI/pathology_tumor_detection); [StarDist](https://github.com/stardist/stardist); [Shubham's public poster](https://www.linkedin.com/feed/update/urn:li:activity:7535197163698614272/).

The PDF brief is reproducible using PyMuPDF: python pdf_report.py --results results/full.

## Completed pilot evidence

[Technical report PDF](outputs/Cynaps_Whole_Slide_Pathology_V2.pdf), [detailed report](outputs/report.md), exact cohort and derived scores are archived in outputs. The 10-slide run includes 672 matched regions, 6,048 detector observations and 320 nuclei stability observations. Use the archived cohort to replay the exact input selection:

    python acquire.py --manifest outputs/selected.json

To regenerate the report from archived results without model downloads:

    python report.py --results outputs
    python pdf_report.py --results outputs
