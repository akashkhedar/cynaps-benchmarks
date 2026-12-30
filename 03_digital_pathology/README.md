# Cynaps Digital Pathology Robustness Benchmark

Reproducible paired stress test for two distinct digital pathology tasks. Uses frozen pretrained weights and public ground truth. No fine-tuning or vendor APIs are required.

| Task | Public data | Model | Primary metric |
| --- | --- | --- | --- |
| Colorectal tissue classification | PathMNIST, official 7,180-image test partition | MedMNIST reference ResNet-18 (28px, published replicate 1) | Accuracy |
| Nuclei instance segmentation | NuInsSeg, 665 H&E patches from 31 organs | StarDist 2D_versatile_he | Panoptic quality |

## Setup for fresh inference

Use a separate Python 3.11 environment for fresh pathology inference; the repository-root setup is for the chest X-ray and speech studies. To review the archived results instead, [regenerate the HTML report](#archived-measured-evidence) without installing these dependencies.

Python 3.11 and a CPU suffice. GPU is optional for classification. On Windows TensorFlow 2.15 runs on CPU. From this directory (PowerShell):

```powershell
uv venv --python 3.11
uv pip install -r requirements.txt
```

Activate the environment using `.venv/Scripts/Activate.ps1` or use its Python executable directly. On Linux/macOS use `source .venv/bin/activate`.

## Prepare the inputs

The official archives are public. Inputs and local outputs are intentionally excluded from version control. The range extractor reads only selected members of a ZIP; if a server rejects HTTP ranges, download the full ZIP and substitute its local path.

```powershell
New-Item -ItemType Directory -Force inputs
curl.exe -fL "https://zenodo.org/records/10519652/files/pathmnist.npz?download=1" -o inputs/pathmnist.npz
python remote_zip.py "https://zenodo.org/api/records/7782114/files/weights_pathmnist.zip/content" --member resnet18_28_1.pth --output inputs
curl.exe -fL "https://github.com/stardist/stardist-models/releases/download/v0.1/python_2D_versatile_he.zip" -o inputs/stardist.zip
Expand-Archive inputs/stardist.zip inputs/stardist_he
python prepare_nuinsseg.py "https://zenodo.org/api/records/10518968/files/NuInsSeg.zip/content" --per-organ 1 --output inputs/nuinsseg
```

Expected published digest of PathMNIST NPZ (MD5): `a8b06965200029087d5bd730944a56c1`.
StarDist ZIP (SHA256): `f1696ef0631bd7e1c0e5c0d3017e2b4c6a95e284c6aab9c22fc2f08317817b28`.
Full MedMNIST PathMNIST checkpoint archive (MD5): `90b4fb5cc399a4caaba8401c438d43c5`.
Full NuInsSeg ZIP (MD5): `08f9a33e23e983d82ee93aa58e69d095`. When using ranges, full archive digests cannot be verified; ZIP individual-member CRC checks and output model hashes are recorded.

NuInsSeg uses modified labeled TIFF masks and the matching binary vague-area PNG mask. The preparation script writes a CSV with `id,group,image,mask,ignore`. For an exhaustive run, prepare with `--per-organ 0`; this may consume substantial network and local compute.

## Run

```powershell
python benchmark.py --task classification --dataset inputs/pathmnist.npz --model inputs/resnet18_28_1.pth --output results/classification_full --device cpu
python benchmark.py --task segmentation --dataset inputs/nuinsseg/manifest.csv --model inputs/stardist_he --output results/segmentation
python report.py --classification results/classification_full
python -m unittest -v test_benchmark
```

The full classification command uses the official test set. Set `--limit 900` to select an approximately class-balanced deterministic sample. Segmentation defaults to all cases in the provided manifest. Both runs use seed 42 and the same cases for every condition.

## Outputs

- `results/classification_full/summary.json` and `results/segmentation/summary.json`: measured baseline and perturbation metrics, paired deltas, confidence intervals, dependencies, model hashes, and failure indexes.
- Each run's `cases.csv`: individual paired predictions / segmentation metrics.
- Up to three failure panels per perturbation, showing original and perturbed pixels and model behavior.
- `results/report.html`: professional technical report with source links, actual results, failure panels, and limitations. It explicitly marks any unavailable run pending.

Classification reports accuracy, balanced accuracy, macro-F1, confusion matrix, class recall, total prediction flip and newly incorrect rates. Segmentation reports foreground Dice and IoU, instance F1 and panoptic quality at strict IoU > 0.5, and absolute nucleus-count error. All segmentation metrics exclude ambiguous pixels. Confidence intervals bootstrap paired patch differences for classification and paired organ-group differences for segmentation (1,000 draws, seed 42).

## Scope and sources

The simulated shifts use H/E component multipliers (0.75 or 1.25), Gaussian blur, half-resolution bilinear resampling, and JPEG quality 50. No labels are resampled. Fixed inference preprocessing is identical for every condition. Synthetic perturbations are controlled signals for model fragility, and are not a substitute for external scanner/site validation. The low-resolution PathMNIST task and sampled NuInsSeg pilot are exploratory. StarDist training overlap with NuInsSeg has not been independently audited.

- [PathMNIST official dataset](https://doi.org/10.5281/zenodo.10519652) and [reference experiments](https://github.com/MedMNIST/experiments)
- [Official MedMNIST pretrained weights](https://doi.org/10.5281/zenodo.7782113)
- [NuInsSeg Zenodo](https://doi.org/10.5281/zenodo.10518968) and [dataset publication](https://doi.org/10.1038/s41597-024-03117-2)
- [StarDist reference code and pretrained H&E weights](https://github.com/stardist/stardist)

Respect the original input and model licenses when redistributing data or weights.


## Archived measured evidence

The [technical PDF](docs/Cynaps_Digital_Pathology_Robustness_Benchmark.pdf) summarizes the completed run. The outputs directory includes 57,688 paired per-condition rows, summaries, selected failure panels, and the NuInsSeg sample manifest. The setup and run instructions above produce fresh local results. To regenerate the HTML report directly from archived results, run this command from the `03_digital_pathology/` directory. It uses only the Python standard library; no dependencies, model weights or dataset downloads are needed.

```bash
python report.py --classification outputs/classification_full --segmentation outputs/segmentation --output results/report.html
```

To regenerate the PDF, install PyMuPDF, then copy the two task output directories into results and run python pdf_report.py.
