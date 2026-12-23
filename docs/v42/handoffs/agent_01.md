# Agent 01 | Historical replay and missed faults

Status complete on feature/pulsecheck-v4.2 from ce2ce9f. Integration commit is recorded centrally. Run python -m experiments.v42.forensics from the repository with V41 cache, MIMII development WAVs and the historical BEATs embedding cache. No training, confirmation or threshold selection. Ruff passed after automatic import ordering and both tests passed, including held-out label invariance and ties.

The script verifies fold hash, exact labeled queries, ordered healthy banks, all study scores and historical M0/M12 per-unit AUC, false alarms and misses. The primary cutoff is the weighted V41 study rule from other healthy machines. Secondary calibration.py quantile results are distinct. No abstention. All 6,240 query-draw decisions per method represent 1,248 recordings on only six machines. One query is repeated under five banks. Results do not establish independent generalization.

| Detector | Macro AUC | False positives | Misses | Diagnostic recall at 5% FPR |
|---|---:|---:|---:|---:|
| V4 M0 | .88674 | .06543 | .49667 | .65467 |
| V4.1 M12 | .90456 | .05494 | .47933 | .67967 |
| V4.1 envelope + BEATs | .91423 | .05525 | .48533 | .66667 |

## Where faults were missed

| Unit | M12 missed of 500 | Transfer compatible | Rank overlap | Another bank detects | Always missed of 100 recordings |
|---|---:|---:|---:|---:|---:|
| Fan 00 | 313 | 1 | 312 | 128 | 37 |
| Fan 02 | 328 | 298 | 30 | 8 | 64 |
| Fan 04 | 380 | 147 | 233 | 70 | 62 |
| Pump 00 | 89 | 66 | 23 | 34 | 11 |
| Pump 02 | 270 | 65 | 205 | 35 | 47 |
| Pump 04 | 58 | 22 | 36 | 58 | 0 |

In 599 of 1,438 missed decisions, at most 5% of same-draw local healthy scores equal or exceed the fault score. This is retrospective evidence of possible threshold transfer issues. No local threshold was deployed. The remaining 839 overlap the healthy ranking. The 333 decisions recovered by another bank overlap these groups. Of 600 distinct fault clips, 350 were missed at least once and 221 always. Across the three primary methods 902 fault decisions were missed jointly.

Fan 02 has .9826 AUC and 94% retrospective recall but misses 65.6% with a transferred cutoff. Fan 00 AUC falls .8430 to .7339 and M12 false alarms reach 19.07%, making a simple lower threshold unattractive. Fan 04 retrospective recall falls .840 to .528. Pump 02 misses 54% despite zero false alarms and shows substantial rank overlap. The fixed mixture is less suitable than M0 for some machines. No post hoc switching is warranted.

Gain-sensitive ablations M3 and M10 detect 103 and 203 M12 misses respectively, but also miss many other faults. The 2.5 s prefix M12 probe detects 78 M12 misses. These are overlapping counterexamples, not causal counts. State labels, measured microphone gain, isolated event times and background sources are missing. All 1,438 underlying causes remain unverified. Revisit transfer with external healthy sessions, and use Agent 04 for full window coverage.

## Files

experiments/v42/forensics.json contains summary and unit confusion counts. .cache/v42/forensics/predictions.jsonl holds 6,240 private rows with all branch scores, cutoff, signed relative margin, identity, measured dBFS, clipping, RMS variability and unknown operating state. Six PNGs alongside it contain score histograms, restricted ROC curves, level scatter, disagreement, draw sensitivity and illustrative spectrograms. No model inference latency or package size can be inferred from cached replay. Per-unit comparisons and draw ranges describe uncertainty. Consult the common evaluator for confidence intervals and expanded draws.
