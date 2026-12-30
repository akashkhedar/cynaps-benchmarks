# Release verification

Verified December 30, 2026 with Python 3.13.5 and the archived input data.

| Check | Result |
| --- | --- |
| VinDr-CXR raw 69,052 annotation rows → reader statistics | Exact match (all JSON fields) |
| VinDr-CXR saved 15,000/50 predictions → calibration and drift statistics | Exact match (all JSON fields) |
| VinDr-CXR seed-42 manifest | Exact 50 image IDs in original order |
| SpeechOcean762 raw expert scores and parquet metadata → reliability | Exact match of all released aggregate fields |
| SpeechOcean762 saved ASR outputs → digit-normalized WER, correlations, strata and paired drift | Exact match of all released aggregate fields |
| VinDr-CXR matched-pixel comparison | 50 images, median Pearson r = 0.9999 |
| CXR fresh GPU inference smoke test | 2 scans completed |
| Whisper fresh GPU inference smoke test | 2 clips, native and 8 kHz simulated, finite confidence scores |
| Plotting | Six regenerated charts |

The released CXR scripts operate without the Cynaps service. The archival CXR plot styling, proprietary service integration and full fresh model inference were not independently rerun. GPU inference dependencies are documented separately from the verified statistics environment. The dataset files must be obtained from their respective providers.

