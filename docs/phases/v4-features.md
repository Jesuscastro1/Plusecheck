# Acoustic controls v4-features-001

Six MIMII development units provided 208 queries each, 1,248 total. Each used five healthy references from frozen draw zero. Path and decoded-audio checks excluded enrollment overlap within unit. No model fitting, quality rejection, DCASE or new confirmation data. We simulated narrowband contamination by adding a 1 kHz sine at the reference RMS to rank 0, then ranks 0 and 1. No source recording was changed.

| Macro ROC AUC | Clean | 20% | 40% |
|---|---:|---:|---:|
| RMS | .8881 | .8297 | .7949 |
| Centroid | .7387 | .7348 | .6878 |
| Bandwidth | .7805 | .6965 | .6258 |
| Spectral kurtosis | .7782 | .7636 | .7097 |
| Median Welch | .8650 | .8643 | .8644 |
| Nearest Welch | .8795 | .8791 | .8785 |
| RMS-normalized Welch | .8616 | .8340 | .7760 |
| Median envelope | .8991 | .8540 | .8015 |
| Combined | .8910 | .8730 | .8549 |

Raw envelope led clean macro AUC but trailed RMS on three units. Nearest Welch was relatively stable for this one tone. These rankings are exploratory. A single draw and artificial corruption cannot establish robustness to machine faults, mode shifts, phone gain or independent sessions.

Distances average absolute differences from per-bin medians, or use the nearest reference. MAD variants divide by the larger of 2 dB and 1.4826 times median absolute deviation. RMS normalization subtracts level in dB, without perceptual weighting. Combined averages raw Welch, normalized Welch and normalized envelope distances. The complete 15 controls and per-unit scores are in experiments/v4/features.json.

Reproduce with .venv/Scripts/python -m tools.research.v4_features. Ruff initially flagged one long hypothesis line. Shortening the metadata fixed it. Format and lint passed and source fingerprint matched.
