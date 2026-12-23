# V41-E029–032 • Threshold transfer

Run uv run python -m experiments.v41.calibration after creating the study cache. Each held-out development unit uses the higher empirical 95th percentile of healthy scores from the other five units. Scores at or above the threshold alert. This fixed comparison was chosen before inspecting transfer metrics. The development machines have been studied before. No independent confirmation or deployment promotion.

Each unit contributes 108 healthy and 100 abnormal recordings per draw. Five repeated draws give 6,240 decisions on 1,248 recordings. Every cached score is counted. Coverage is 100% and abstention is 0% within this evaluation, with no simulated microphone quality filter. Results do not characterize enrollment failures.

| Score | Mean draw AUC | Actual false positives | Missed faults |
|---|---:|---:|---:|
| M0 raw envelope | .8867 | 6.51% | 49.70% |
| M1 per-bin MAD scaling | .8924 | 6.27% | 38.43% |
| M12 mixed and shifted | .9046 | 5.43% | 48.17% |
| Half-reference offset | .8867 | 6.02% | 43.03% |
| Reference scale | .8867 | 5.83% | 47.20% |
| Envelope / 10 + 10 × BEATs nearest cosine | .9142 | 5.49% | 48.73% |

None transferred at or below the target false-positive rate. M1 reduced misses by 11.27 percentage points relative to M0 but flagged 22.4% of healthy fan 00 decisions. Fusion missed 92.2% of fan 02 faults. Within-unit separation can coexist with very different score levels. Neither category thresholds nor a common median plus 1.645 scaled MAD consistently controlled false alarms. The half-reference offset is a simple shrinkage heuristic. No reliable extreme quantile can be estimated directly from five recordings.

| M1 training target | Observed false positives | Observed sensitivity |
|---|---:|---:|
| 1% FPR | 1.51% | 38.87% |
| 2.5% FPR | 3.52% | 48.53% |
| 5% FPR | 6.27% | 61.57% |
| 10% FPR | 11.36% | 71.67% |
| 80% sensitivity | 21.33% | 81.03% |
| 90% sensitivity | 43.86% | 89.13% |

The JSON stores fixed cutoffs per excluded machine, per-draw and per-unit confusion counts, category and equal-error-cost variants, descriptive ROC points, score percentiles and 21 curve samples per unit ordered as unit index, threshold, FPR, recall, precision. Descriptive ROC and precision-recall summaries use evaluation labels for reporting only. No probabilities, exchangeability guarantee, reliable operating-state strata or stable isotonic mapping are claimed.

The synthetic history control compares immediate, two of three, consecutive, EWMA, CUSUM and rolling median rules. An illustrative event at twice threshold triggers all policies immediately. MIMII has no assumed chronology. Keep history descriptive until independent sequences establish effects. Repeat recordings can supplement evidence without suppressing severe events. Reject incompatible conditions and distinguish insufficient evidence from normal operation.

Ruff and two tests passed, including perturbing the held-out labels and scores while holding thresholds fixed. Sandbox pytest cache writes were denied.
