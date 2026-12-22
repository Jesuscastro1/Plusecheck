# Phase 2.1 paired recording comparisons

Generated with `python tools/research/compare21.py` from archived development scores. A dash indicates missing evidence. Pending comparisons require all 18 paired cells. See [all methods](../../experiments/phase-2.1/comparison.csv), [individual cells](../../experiments/phase-2.1/comparison-cells.csv) and [matched contrasts](../../experiments/phase-2.1/comparison-pairs.csv).

## Consolidated ROC AUC

The macro averages seeds within unit and then units equally. The worst score is the weakest unit mean. Partial rows are descriptive on available cells only. The floors column gives RMS, healthy MAD mean, MAD top 5% and MAD p95 on those same units in that order. The final classification compares against the highest of these four. The CSV includes its paired interval and whether the point estimate beats all four. No floor requires a training seed.

F1 marks sparse support in two filters. F11 identifies the previous normal-loss selection protocol. These tags document exposure, without assigning causation. The historical screen and legacy full runs use padded-patch means. Corrected runs use synthetic selection and valid overlap-averaged maps. Their top5 denotes the highest 5% of map cells. The V2.1 cutoff is 20 Hz historically and 100 Hz in corrected runs.

| Stage | Model | Score | Cells | Macro | Fan | Pump | Worst | pAUC | Control | Δ [95% CI] | Floors | Tag | vs strongest floor |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| floor | rms | rms | 6 | 0.673 | 0.661 | 0.684 | 0.324 | 0.739 | mad_top5 | -0.031 [-0.061, 0.000] | 0.673 / 0.679 / 0.703 / 0.681 | none | baseline |
| floor | mad_mean | mad_mean | 6 | 0.679 | 0.670 | 0.687 | 0.385 | 0.641 | mad_top5 | -0.024 [-0.045, -0.004] | 0.673 / 0.679 / 0.703 / 0.681 | none | baseline |
| floor | mad_top5 | mad_top5 | 6 | 0.703 | 0.731 | 0.676 | 0.247 | 0.678 | mad_top5 | +0.000 [0.000, 0.000] | 0.673 / 0.679 / 0.703 / 0.681 | none | baseline |
| floor | mad_p95 | mad_p95 | 6 | 0.681 | 0.710 | 0.653 | 0.263 | 0.669 | mad_top5 | -0.022 [-0.034, -0.009] | 0.673 / 0.679 / 0.703 / 0.681 | none | baseline |
| screen | V3.1 | mean | 18 | 0.598 | 0.687 | 0.509 | 0.195 | 0.601 | V3.0 | pending | 0.673 / 0.679 / 0.703 / 0.681 | F11 F1 | performance regression |
| screen | V2 | mean | 18 | 0.642 | 0.713 | 0.572 | 0.281 | 0.588 | mad_top5 | -0.061 [-0.084, -0.038] | 0.673 / 0.679 / 0.703 / 0.681 | F11 | performance regression |
| screen | V2.1 | mean | 2 | 0.518 | 0.864 | 0.172 | 0.172 | 0.583 | V2 | -0.062 [-0.087, -0.040] | 0.708 / 0.604 / 0.607 / 0.568 | F11 F1 | insufficient evidence |
| screen | V2.2 | mean | 2 | 0.550 | 0.869 | 0.231 | 0.231 | 0.569 | V2.1 | +0.032 [0.004, 0.059] | 0.708 / 0.604 / 0.607 / 0.568 | F11 F1 | insufficient evidence |
| screen | V3.0 | mean | 2 | 0.554 | 0.876 | 0.232 | 0.232 | 0.592 | V2.2 | +0.004 [-0.019, 0.027] | 0.708 / 0.604 / 0.607 / 0.568 | F11 F1 | insufficient evidence |
| screen | V3.2 | mean | 2 | 0.528 | 0.864 | 0.191 | 0.191 | 0.588 | V3.1 | -0.012 [-0.022, -0.002] | 0.708 / 0.604 / 0.607 / 0.568 | F11 F1 | insufficient evidence |
| screen | V3.3 | mean | 2 | 0.491 | 0.775 | 0.207 | 0.207 | 0.557 | V3.1 | -0.049 [-0.073, -0.024] | 0.708 / 0.604 / 0.607 / 0.568 | F11 F1 | insufficient evidence |
| screen | V3.4 | mean | 2 | 0.535 | 0.906 | 0.164 | 0.164 | 0.601 | V3.1 | -0.005 [-0.029, 0.019] | 0.708 / 0.604 / 0.607 / 0.568 | F11 F1 | insufficient evidence |
| screen | V3.5 | mean | 2 | 0.559 | 0.883 | 0.234 | 0.234 | 0.585 | V3.1 | +0.019 [0.004, 0.034] | 0.708 / 0.604 / 0.607 / 0.568 | F11 F1 | insufficient evidence |
| screen | C5 | mean | 2 | 0.569 | 0.878 | 0.260 | 0.260 | 0.590 | V3.1 | +0.029 [0.017, 0.041] | 0.708 / 0.604 / 0.607 / 0.568 | F11 F1 | insufficient evidence |
| screen | C6 | mean | 2 | 0.555 | 0.887 | 0.222 | 0.222 | 0.579 | V3.1 | +0.015 [0.002, 0.028] | 0.708 / 0.604 / 0.607 / 0.568 | F11 F1 | insufficient evidence |
| screen | D1 | mean | 2 | 0.528 | 0.877 | 0.178 | 0.178 | 0.584 | V3.1 | -0.012 [-0.035, 0.011] | 0.708 / 0.604 / 0.607 / 0.568 | F11 F1 | insufficient evidence |
| screen | D6 | mean | 2 | 0.538 | 0.866 | 0.211 | 0.211 | 0.589 | V3.1 | -0.001 [-0.022, 0.019] | 0.708 / 0.604 / 0.607 / 0.568 | F11 F1 | insufficient evidence |
| screen | D7 | mean | 2 | 0.585 | 0.863 | 0.307 | 0.307 | 0.594 | V3.1 | +0.045 [0.034, 0.058] | 0.708 / 0.604 / 0.607 / 0.568 | F11 F1 | insufficient evidence |
| screen | B3 | mean | 2 | 0.525 | 0.916 | 0.134 | 0.134 | 0.613 | V2.1 | +0.007 [-0.006, 0.019] | 0.708 / 0.604 / 0.607 / 0.568 | F11 | insufficient evidence |
| screen | B4 | mean | 2 | 0.525 | 0.933 | 0.116 | 0.116 | 0.621 | B3 | -0.000 [-0.015, 0.014] | 0.708 / 0.604 / 0.607 / 0.568 | F11 | insufficient evidence |
| legacy | V3.1 | mean | 18 | 0.408 | 0.458 | 0.357 | 0.254 | 0.501 | V3.0 | -0.256 [-0.285, -0.228] | 0.673 / 0.679 / 0.703 / 0.681 | F11 F1 | performance regression |
| legacy | V2 | mean | 18 | 0.527 | 0.577 | 0.477 | 0.329 | 0.561 | mad_top5 | -0.176 [-0.203, -0.148] | 0.673 / 0.679 / 0.703 / 0.681 | F11 | performance regression |
| legacy | V2.1 | mean | 18 | 0.447 | 0.452 | 0.443 | 0.209 | 0.539 | V2 | -0.079 [-0.099, -0.060] | 0.673 / 0.679 / 0.703 / 0.681 | F11 F1 | performance regression |
| legacy | V2.2 | mean | 18 | 0.486 | 0.480 | 0.491 | 0.224 | 0.578 | V2.1 | +0.038 [0.029, 0.048] | 0.673 / 0.679 / 0.703 / 0.681 | F11 F1 | performance regression |
| legacy | V3.0 | mean | 18 | 0.663 | 0.685 | 0.641 | 0.315 | 0.624 | V2.2 | +0.178 [0.151, 0.205] | 0.673 / 0.679 / 0.703 / 0.681 | F11 F1 | performance regression |
| legacy | V3.2 | mean | 2 | 0.526 | 0.526 | 0.526 | 0.526 | 0.521 | V3.1 | +0.024 [-0.000, 0.048] | 0.684 / 0.792 / 0.789 / 0.804 | F11 F1 | insufficient evidence |
| corrected | V2 | mean | 18 | 0.481 | 0.580 | 0.383 | 0.321 | 0.525 | mad_top5 | -0.222 [-0.251, -0.194] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V2 | top5 | 18 | 0.480 | 0.545 | 0.416 | 0.276 | 0.541 | mad_top5 | -0.223 [-0.254, -0.190] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V2 | p95 | 18 | 0.503 | 0.590 | 0.416 | 0.312 | 0.530 | mad_top5 | -0.201 [-0.230, -0.171] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | Cut64 | mean | 18 | 0.486 | 0.541 | 0.431 | 0.372 | 0.522 | V2 | +0.005 [-0.009, 0.019] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | Cut64 | top5 | 18 | 0.462 | 0.486 | 0.437 | 0.344 | 0.533 | V2 | -0.019 [-0.034, -0.002] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | Cut64 | p95 | 18 | 0.496 | 0.530 | 0.463 | 0.377 | 0.528 | V2 | -0.006 [-0.022, 0.010] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | Raw128 | mean | 18 | 0.370 | 0.466 | 0.275 | 0.231 | 0.497 | V2 | -0.111 [-0.131, -0.091] | 0.673 / 0.679 / 0.703 / 0.681 | F1 | performance regression |
| corrected | Raw128 | top5 | 18 | 0.380 | 0.420 | 0.340 | 0.229 | 0.495 | V2 | -0.101 [-0.122, -0.078] | 0.673 / 0.679 / 0.703 / 0.681 | F1 | performance regression |
| corrected | Raw128 | p95 | 18 | 0.393 | 0.462 | 0.324 | 0.233 | 0.498 | V2 | -0.110 [-0.131, -0.088] | 0.673 / 0.679 / 0.703 / 0.681 | F1 | performance regression |
| corrected | Hz50 | mean | 18 | 0.370 | 0.513 | 0.228 | 0.149 | 0.509 | Raw128 | -0.000 [-0.012, 0.012] | 0.673 / 0.679 / 0.703 / 0.681 | F1 | performance regression |
| corrected | Hz50 | top5 | 18 | 0.379 | 0.471 | 0.287 | 0.228 | 0.500 | Raw128 | -0.001 [-0.015, 0.014] | 0.673 / 0.679 / 0.703 / 0.681 | F1 | performance regression |
| corrected | Hz50 | p95 | 18 | 0.389 | 0.502 | 0.275 | 0.177 | 0.508 | Raw128 | -0.004 [-0.018, 0.010] | 0.673 / 0.679 / 0.703 / 0.681 | F1 | performance regression |
| corrected | FFT2048 | mean | 18 | 0.379 | 0.499 | 0.259 | 0.110 | 0.518 | Raw128 | +0.009 [-0.010, 0.026] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | FFT2048 | top5 | 18 | 0.386 | 0.444 | 0.327 | 0.135 | 0.527 | Raw128 | +0.006 [-0.016, 0.027] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | FFT2048 | p95 | 18 | 0.403 | 0.505 | 0.300 | 0.098 | 0.528 | Raw128 | +0.010 [-0.011, 0.030] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | Drop | mean | 18 | 0.375 | 0.482 | 0.267 | 0.201 | 0.499 | Raw128 | +0.004 [-0.003, 0.011] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | Drop | top5 | 18 | 0.395 | 0.447 | 0.342 | 0.205 | 0.496 | Raw128 | +0.015 [0.006, 0.024] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | Drop | p95 | 18 | 0.399 | 0.474 | 0.323 | 0.207 | 0.502 | Raw128 | +0.006 [-0.002, 0.015] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V2.1 | mean | 18 | 0.418 | 0.595 | 0.240 | 0.228 | 0.519 | Cut64 | -0.068 [-0.091, -0.044] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V2.1 | top5 | 18 | 0.439 | 0.586 | 0.291 | 0.230 | 0.512 | Cut64 | -0.023 [-0.048, 0.002] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V2.1 | p95 | 18 | 0.439 | 0.594 | 0.283 | 0.263 | 0.522 | Cut64 | -0.058 [-0.082, -0.031] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V2.2 | mean | 18 | 0.586 | 0.646 | 0.526 | 0.251 | 0.610 | V2.1 | +0.168 [0.152, 0.185] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V2.2 | top5 | 18 | 0.589 | 0.634 | 0.544 | 0.282 | 0.623 | V2.1 | +0.150 [0.131, 0.170] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V2.2 | p95 | 18 | 0.595 | 0.643 | 0.548 | 0.239 | 0.618 | V2.1 | +0.156 [0.139, 0.175] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.0 | mean | 18 | 0.657 | 0.707 | 0.607 | 0.344 | 0.643 | V2.2 | +0.071 [0.058, 0.085] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.0 | top5 | 18 | 0.666 | 0.710 | 0.622 | 0.380 | 0.656 | V2.2 | +0.077 [0.062, 0.093] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.0 | p95 | 18 | 0.657 | 0.705 | 0.609 | 0.335 | 0.653 | V2.2 | +0.062 [0.048, 0.076] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.1 | mean | 18 | 0.526 | 0.591 | 0.461 | 0.276 | 0.562 | V3.0 | -0.132 [-0.148, -0.115] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.1 | top5 | 18 | 0.543 | 0.574 | 0.513 | 0.321 | 0.574 | V3.0 | -0.123 [-0.143, -0.103] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.1 | p95 | 18 | 0.538 | 0.577 | 0.500 | 0.285 | 0.574 | V3.0 | -0.119 [-0.136, -0.102] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.2 | mean | 18 | 0.519 | 0.595 | 0.443 | 0.263 | 0.586 | V3.1 | -0.007 [-0.020, 0.005] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.2 | top5 | 18 | 0.533 | 0.578 | 0.489 | 0.339 | 0.589 | V3.1 | -0.010 [-0.025, 0.005] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.2 | p95 | 18 | 0.533 | 0.590 | 0.475 | 0.278 | 0.591 | V3.1 | -0.006 [-0.020, 0.007] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | C5 | mean | 18 | 0.561 | 0.635 | 0.487 | 0.307 | 0.594 | V3.1 | +0.035 [0.023, 0.047] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | C5 | top5 | 18 | 0.554 | 0.622 | 0.486 | 0.311 | 0.594 | V3.1 | +0.011 [-0.002, 0.024] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | C5 | p95 | 18 | 0.565 | 0.625 | 0.504 | 0.309 | 0.606 | V3.1 | +0.026 [0.014, 0.040] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | C6 | mean | 18 | 0.553 | 0.585 | 0.521 | 0.195 | 0.585 | V3.1 | +0.027 [0.009, 0.044] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | C6 | top5 | 18 | 0.571 | 0.575 | 0.567 | 0.267 | 0.596 | V3.1 | +0.028 [0.007, 0.048] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | C6 | p95 | 18 | 0.562 | 0.590 | 0.535 | 0.203 | 0.585 | V3.1 | +0.024 [0.004, 0.043] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.3 | mean | 18 | 0.583 | 0.613 | 0.552 | 0.202 | 0.621 | V3.1 | +0.057 [0.042, 0.072] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.3 | top5 | 18 | 0.597 | 0.617 | 0.577 | 0.267 | 0.623 | V3.1 | +0.054 [0.037, 0.070] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.3 | p95 | 18 | 0.597 | 0.622 | 0.572 | 0.194 | 0.632 | V3.1 | +0.059 [0.044, 0.075] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | D1 | mean | 18 | 0.405 | 0.543 | 0.266 | 0.258 | 0.517 | V3.1 | -0.121 [-0.136, -0.106] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | D1 | top5 | 18 | 0.419 | 0.533 | 0.306 | 0.269 | 0.513 | V3.1 | -0.124 [-0.140, -0.109] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | D1 | p95 | 18 | 0.427 | 0.538 | 0.316 | 0.269 | 0.520 | V3.1 | -0.111 [-0.128, -0.096] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN1 | mean | 18 | 0.606 | 0.639 | 0.573 | 0.052 | 0.610 | V2 | +0.124 [0.099, 0.150] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN1 | top5 | 18 | 0.625 | 0.631 | 0.619 | 0.129 | 0.634 | V2 | +0.144 [0.116, 0.172] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN1 | p95 | 18 | 0.621 | 0.687 | 0.555 | 0.045 | 0.637 | V2 | +0.118 [0.093, 0.143] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN2 | mean | 18 | 0.618 | 0.651 | 0.584 | 0.020 | 0.638 | DN1 | +0.012 [-0.001, 0.024] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN2 | top5 | 18 | 0.644 | 0.663 | 0.626 | 0.074 | 0.650 | DN1 | +0.020 [0.008, 0.030] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN2 | p95 | 18 | 0.614 | 0.681 | 0.547 | 0.030 | 0.643 | DN1 | -0.007 [-0.019, 0.005] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN3-11 | mean | 18 | 0.624 | 0.694 | 0.553 | 0.036 | 0.618 | DN1 | +0.018 [0.010, 0.026] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN3-11 | top5 | 18 | 0.655 | 0.698 | 0.611 | 0.137 | 0.653 | DN1 | +0.030 [0.021, 0.039] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN3-11 | p95 | 18 | 0.629 | 0.727 | 0.530 | 0.037 | 0.628 | DN1 | +0.008 [-0.000, 0.016] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN3-32 | mean | 18 | 0.640 | 0.710 | 0.570 | 0.082 | 0.665 | DN1 | +0.034 [0.022, 0.047] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN3-32 | top5 | 18 | 0.661 | 0.704 | 0.619 | 0.149 | 0.669 | DN1 | +0.036 [0.024, 0.049] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN3-32 | p95 | 18 | 0.645 | 0.739 | 0.551 | 0.072 | 0.668 | DN1 | +0.025 [0.013, 0.036] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN4-4 | mean | 18 | 0.637 | 0.692 | 0.581 | 0.082 | 0.645 | DN1 | +0.031 [0.020, 0.042] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN4-4 | top5 | 18 | 0.660 | 0.695 | 0.625 | 0.144 | 0.671 | DN1 | +0.035 [0.023, 0.046] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN4-4 | p95 | 18 | 0.640 | 0.725 | 0.555 | 0.066 | 0.660 | DN1 | +0.020 [0.008, 0.031] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN4-16 | mean | 18 | 0.659 | 0.724 | 0.595 | 0.037 | 0.650 | DN1 | +0.053 [0.044, 0.063] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN4-16 | top5 | 18 | 0.683 | 0.731 | 0.635 | 0.126 | 0.666 | DN1 | +0.058 [0.048, 0.068] | 0.673 / 0.679 / 0.703 / 0.681 | none | no measurable improvement |
| corrected | DN4-16 | p95 | 18 | 0.654 | 0.729 | 0.579 | 0.040 | 0.656 | DN1 | +0.034 [0.024, 0.043] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN4-32 | mean | 18 | 0.608 | 0.625 | 0.591 | 0.058 | 0.624 | DN1 | +0.002 [-0.014, 0.018] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN4-32 | top5 | 18 | 0.637 | 0.651 | 0.623 | 0.163 | 0.630 | DN1 | +0.012 [-0.002, 0.027] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN4-32 | p95 | 18 | 0.605 | 0.624 | 0.587 | 0.083 | 0.629 | DN1 | -0.015 [-0.030, -0.000] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN5-8 | mean | 18 | 0.620 | 0.685 | 0.555 | 0.057 | 0.656 | V2 | +0.139 [0.116, 0.163] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN5-8 | top5 | 18 | 0.640 | 0.671 | 0.609 | 0.169 | 0.666 | V2 | +0.160 [0.133, 0.185] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN5-8 | p95 | 18 | 0.624 | 0.716 | 0.533 | 0.078 | 0.662 | V2 | +0.122 [0.100, 0.146] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN5-16 | mean | 18 | 0.624 | 0.687 | 0.561 | 0.062 | 0.647 | V2 | +0.143 [0.119, 0.167] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN5-16 | top5 | 18 | 0.621 | 0.652 | 0.590 | 0.149 | 0.647 | V2 | +0.141 [0.113, 0.167] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN5-16 | p95 | 18 | 0.618 | 0.702 | 0.534 | 0.074 | 0.638 | V2 | +0.115 [0.092, 0.138] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN5-32 | mean | 18 | 0.605 | 0.655 | 0.556 | 0.115 | 0.622 | V2 | +0.124 [0.104, 0.145] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN5-32 | top5 | 18 | 0.602 | 0.629 | 0.575 | 0.207 | 0.629 | V2 | +0.121 [0.096, 0.147] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN5-32 | p95 | 18 | 0.595 | 0.650 | 0.540 | 0.131 | 0.618 | V2 | +0.092 [0.072, 0.115] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN6-layer | mean | 18 | 0.589 | 0.589 | 0.589 | 0.079 | 0.604 | DN1 | -0.017 [-0.026, -0.008] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN6-layer | top5 | 18 | 0.610 | 0.589 | 0.632 | 0.137 | 0.637 | DN1 | -0.015 [-0.024, -0.005] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN6-layer | p95 | 18 | 0.589 | 0.618 | 0.561 | 0.070 | 0.614 | DN1 | -0.031 [-0.040, -0.023] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN6-none | mean | 18 | 0.615 | 0.650 | 0.580 | 0.048 | 0.649 | DN1 | +0.009 [-0.003, 0.021] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN6-none | top5 | 18 | 0.637 | 0.659 | 0.615 | 0.127 | 0.651 | DN1 | +0.012 [-0.000, 0.024] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | DN6-none | p95 | 18 | 0.625 | 0.694 | 0.556 | 0.042 | 0.652 | DN1 | +0.004 [-0.007, 0.015] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | Slim | mean | 18 | 0.613 | 0.648 | 0.577 | 0.064 | 0.631 | V2 | +0.131 [0.106, 0.157] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | Slim | top5 | 18 | 0.638 | 0.662 | 0.614 | 0.139 | 0.634 | V2 | +0.158 [0.130, 0.185] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | Slim | p95 | 18 | 0.620 | 0.687 | 0.553 | 0.056 | 0.635 | V2 | +0.117 [0.093, 0.142] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | P3 | mean | 18 | 0.628 | 0.725 | 0.532 | 0.062 | 0.666 | V3.1 | +0.103 [0.079, 0.125] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | P3 | top5 | 18 | 0.695 | 0.741 | 0.648 | 0.240 | 0.653 | V3.1 | +0.151 [0.125, 0.175] | 0.673 / 0.679 / 0.703 / 0.681 | none | no measurable improvement |
| corrected | P3 | p95 | 18 | 0.631 | 0.727 | 0.535 | 0.079 | 0.661 | V3.1 | +0.092 [0.066, 0.117] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | P4 | mean | 18 | 0.636 | 0.732 | 0.540 | 0.061 | 0.670 | V3.2 | +0.117 [0.097, 0.137] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | P4 | top5 | 18 | 0.701 | 0.750 | 0.651 | 0.231 | 0.658 | V3.2 | +0.167 [0.146, 0.187] | 0.673 / 0.679 / 0.703 / 0.681 | none | no measurable improvement |
| corrected | P4 | p95 | 18 | 0.636 | 0.735 | 0.536 | 0.071 | 0.667 | V3.2 | +0.103 [0.081, 0.123] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | P5 | mean | 18 | 0.630 | 0.729 | 0.531 | 0.061 | 0.670 | C5 | +0.069 [0.044, 0.094] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | P5 | top5 | 18 | 0.692 | 0.750 | 0.635 | 0.230 | 0.654 | C5 | +0.138 [0.112, 0.163] | 0.673 / 0.679 / 0.703 / 0.681 | none | no measurable improvement |
| corrected | P5 | p95 | 18 | 0.633 | 0.735 | 0.531 | 0.079 | 0.669 | C5 | +0.069 [0.042, 0.095] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | P6 | mean | 18 | 0.631 | 0.712 | 0.549 | 0.089 | 0.653 | C6 | +0.078 [0.061, 0.095] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | P6 | top5 | 18 | 0.690 | 0.721 | 0.659 | 0.267 | 0.646 | C6 | +0.119 [0.100, 0.137] | 0.673 / 0.679 / 0.703 / 0.681 | none | no measurable improvement |
| corrected | P6 | p95 | 18 | 0.629 | 0.711 | 0.547 | 0.103 | 0.652 | C6 | +0.066 [0.049, 0.083] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.4 | mean | 18 | 0.497 | 0.616 | 0.379 | 0.296 | 0.543 | V3.1 | -0.028 [-0.037, -0.019] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.4 | top5 | 18 | 0.522 | 0.619 | 0.424 | 0.314 | 0.548 | V3.1 | -0.022 [-0.032, -0.012] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.4 | p95 | 18 | 0.523 | 0.623 | 0.424 | 0.303 | 0.555 | V3.1 | -0.015 [-0.025, -0.005] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.5 | mean | 18 | 0.498 | 0.618 | 0.377 | 0.255 | 0.548 | V3.1 | -0.028 [-0.036, -0.020] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.5 | top5 | 18 | 0.515 | 0.599 | 0.430 | 0.286 | 0.554 | V3.1 | -0.029 [-0.037, -0.020] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | V3.5 | p95 | 18 | 0.513 | 0.606 | 0.421 | 0.257 | 0.558 | V3.1 | -0.025 [-0.034, -0.017] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | D6 | mean | 18 | 0.509 | 0.617 | 0.400 | 0.310 | 0.553 | V3.1 | -0.017 [-0.024, -0.009] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | D6 | top5 | 18 | 0.523 | 0.593 | 0.452 | 0.347 | 0.555 | V3.1 | -0.021 [-0.029, -0.013] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | D6 | p95 | 18 | 0.517 | 0.601 | 0.434 | 0.332 | 0.560 | V3.1 | -0.021 [-0.030, -0.013] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | D7 | mean | 18 | 0.549 | 0.579 | 0.519 | 0.290 | 0.548 | V3.1 | +0.023 [0.009, 0.038] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | D7 | top5 | 18 | 0.551 | 0.536 | 0.566 | 0.335 | 0.568 | V3.1 | +0.007 [-0.011, 0.025] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | D7 | p95 | 18 | 0.523 | 0.558 | 0.488 | 0.275 | 0.566 | V3.1 | -0.016 [-0.033, 0.002] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | B4 | mean | 18 | 0.497 | 0.557 | 0.437 | 0.090 | 0.574 | FFT2048 | +0.118 [0.103, 0.134] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | B4 | top5 | 18 | 0.503 | 0.533 | 0.472 | 0.097 | 0.599 | FFT2048 | +0.117 [0.101, 0.133] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |
| corrected | B4 | p95 | 18 | 0.501 | 0.564 | 0.439 | 0.077 | 0.591 | FFT2048 | +0.099 [0.083, 0.115] | 0.673 / 0.679 / 0.703 / 0.681 | none | performance regression |

## Paired contrasts

All rows below use mean residuals. The matched contrasts CSV includes top 5% and p95 plus all DN4 against C3–C6 pairs. DN1 is also the 8-wide DN4 reference. C3 is V3.1 and C4 is V3.2. Channel counts do not equate latent sizes. Even C6 has 128 activations against at most 32 in DN4. DN1 and V2 differ in width, context and parameter count. DN5 preserves the V2 encoder. The filter comparison holds the 128-bin V2 architecture fixed. Cut64 isolates the cutoff before changing resolution.

| Group | Model | Control | Paired cells | AUC | Control AUC | Δ [95% CI] |
|---|---|---|---:|---:|---:|---|
| screen | V3.1 | V2 | 18 | 0.598 | 0.642 | -0.044 [-0.057, -0.031] |
| legacy | V3.1 | V2 | 18 | 0.408 | 0.527 | -0.119 [-0.141, -0.098] |
| F1 | Hz50 | Raw128 | 18 | 0.370 | 0.370 | -0.000 [-0.012, 0.012] |
| F1 | V2.1 | Raw128 | 18 | 0.418 | 0.370 | +0.048 [0.031, 0.064] |
| F1 | FFT2048 | Raw128 | 18 | 0.379 | 0.370 | +0.009 [-0.010, 0.026] |
| F1 | Drop | Raw128 | 18 | 0.375 | 0.370 | +0.004 [-0.003, 0.011] |
| corrected | V3.1 | V2 | 18 | 0.526 | 0.481 | +0.044 [0.020, 0.069] |
| F12 | Cut64 | V2 | 18 | 0.486 | 0.481 | +0.005 [-0.009, 0.019] |
| F12 | V2.1 | Cut64 | 18 | 0.418 | 0.486 | -0.068 [-0.091, -0.044] |
| F12 | V2.2 | V2.1 | 18 | 0.586 | 0.418 | +0.168 [0.152, 0.185] |
| F12 | V3.0 | V2.2 | 18 | 0.657 | 0.586 | +0.071 [0.058, 0.085] |
| F12 | V3.1 | V3.0 | 18 | 0.526 | 0.657 | -0.132 [-0.148, -0.115] |
| spatial | V3.2 | V3.1 | 18 | 0.519 | 0.526 | -0.007 [-0.020, 0.005] |
| spatial | C5 | V3.1 | 18 | 0.561 | 0.526 | +0.035 [0.023, 0.047] |
| spatial | C6 | V3.1 | 18 | 0.553 | 0.526 | +0.027 [0.009, 0.044] |
| spatial | V3.3 | V3.1 | 18 | 0.583 | 0.526 | +0.057 [0.042, 0.072] |
| spatial | D1 | V3.1 | 18 | 0.405 | 0.526 | -0.121 [-0.136, -0.106] |
| dense | DN1 | V2 | 18 | 0.606 | 0.481 | +0.124 [0.099, 0.150] |
| dense | DN2 | DN1 | 18 | 0.618 | 0.606 | +0.012 [-0.001, 0.024] |
| dense | DN3-11 | DN1 | 18 | 0.624 | 0.606 | +0.018 [0.010, 0.026] |
| dense | DN3-32 | DN1 | 18 | 0.640 | 0.606 | +0.034 [0.022, 0.047] |
| dense | DN4-4 | DN1 | 18 | 0.637 | 0.606 | +0.031 [0.020, 0.042] |
| dense | DN4-16 | DN1 | 18 | 0.659 | 0.606 | +0.053 [0.044, 0.063] |
| dense | DN4-32 | DN1 | 18 | 0.608 | 0.606 | +0.002 [-0.014, 0.018] |
| dense | DN5-8 | V2 | 18 | 0.620 | 0.481 | +0.139 [0.116, 0.163] |
| dense | DN5-16 | V2 | 18 | 0.624 | 0.481 | +0.143 [0.119, 0.167] |
| dense | DN5-32 | V2 | 18 | 0.605 | 0.481 | +0.124 [0.104, 0.145] |
| dense | DN6-layer | DN1 | 18 | 0.589 | 0.606 | -0.017 [-0.026, -0.008] |
| dense | DN6-none | DN1 | 18 | 0.615 | 0.606 | +0.009 [-0.003, 0.021] |
| supplement | Slim | V2 | 18 | 0.613 | 0.481 | +0.131 [0.106, 0.157] |
| supplement | P3 | V3.1 | 18 | 0.628 | 0.526 | +0.103 [0.079, 0.125] |
| supplement | P4 | V3.2 | 18 | 0.636 | 0.519 | +0.117 [0.097, 0.137] |
| supplement | P5 | C5 | 18 | 0.630 | 0.561 | +0.069 [0.044, 0.094] |
| supplement | P6 | C6 | 18 | 0.631 | 0.553 | +0.078 [0.061, 0.095] |
| supplement | V3.4 | V3.1 | 18 | 0.497 | 0.526 | -0.028 [-0.037, -0.019] |
| supplement | V3.5 | V3.1 | 18 | 0.498 | 0.526 | -0.028 [-0.036, -0.020] |
| supplement | D6 | V3.1 | 18 | 0.509 | 0.526 | -0.017 [-0.024, -0.009] |
| supplement | D7 | V3.1 | 18 | 0.549 | 0.526 | +0.023 [0.009, 0.038] |
| supplement | B4 | FFT2048 | 18 | 0.497 | 0.379 | +0.118 [0.103, 0.134] |
| matched count | DN4-16 | P3 | 18 | 0.659 | 0.628 | +0.031 [0.013, 0.050] |
| matched count | DN1 | P4 | 18 | 0.606 | 0.636 | -0.030 [-0.047, -0.012] |
| matched count | DN4-32 | P5 | 18 | 0.608 | 0.630 | -0.022 [-0.043, -0.001] |
| matched count | DN4-4 | P6 | 18 | 0.637 | 0.631 | +0.006 [-0.015, 0.027] |

## Interpretation

No completed corrected series exceeds all four model-free floors.

- Hz50 against Raw128 — no measurable improvement (-0.000 [-0.012, 0.012]).

- V2.1 against Raw128 — supported improvement (+0.048 [0.031, 0.064]).

- FFT2048 against Raw128 — promising but inconclusive (+0.009 [-0.010, 0.026]).

- Drop against Raw128 — promising but inconclusive (+0.004 [-0.003, 0.011]).

- Cut64 against V2 — promising but inconclusive (+0.005 [-0.009, 0.019]).

- V2.1 against Cut64 — performance regression (-0.068 [-0.091, -0.044]).

- V2.2 against V2.1 — supported improvement (+0.168 [0.152, 0.185]).

- V3.0 against V2.2 — supported improvement (+0.071 [0.058, 0.085]).

- V3.1 against V3.0 — performance regression (-0.132 [-0.148, -0.115]).

- DN1 against V2 — supported improvement (+0.124 [0.099, 0.150]).

- DN2 against DN1 — promising but inconclusive (+0.012 [-0.001, 0.024]).

- DN3-11 against DN1 — supported improvement (+0.018 [0.010, 0.026]).

- DN3-32 against DN1 — supported improvement (+0.034 [0.022, 0.047]).

- DN4-4 against DN1 — supported improvement (+0.031 [0.020, 0.042]).

- DN4-16 against DN1 — supported improvement (+0.053 [0.044, 0.063]).

- DN4-32 against DN1 — promising but inconclusive (+0.002 [-0.014, 0.018]).

- DN5-8 against V2 — supported improvement (+0.139 [0.116, 0.163]).

- DN5-16 against V2 — supported improvement (+0.143 [0.119, 0.167]).

- DN5-32 against V2 — supported improvement (+0.124 [0.104, 0.145]).

- DN6-layer against DN1 — performance regression (-0.017 [-0.026, -0.008]).

- DN6-none against DN1 — promising but inconclusive (+0.009 [-0.003, 0.021]).

## Statistical scope

For each unit, draw 2,000 paired recording bootstraps separately within each label using seeds 21000–21005, ordered fan then pump and 00, 02, 04. Reuse the same recording counts across models and training seeds. AUC uses positive versus negative score comparisons with half credit for ties. Intervals are percentile intervals of paired differences. pAUC is standardized through FPR .10. All comparisons condition on these development units and fitted weights. Intervals are unadjusted for multiplicity. The strongest floor is identified descriptively on the same data. Treat findings as exploratory and retain all adverse results. Recording discrimination supplies no evidence of event timing.
