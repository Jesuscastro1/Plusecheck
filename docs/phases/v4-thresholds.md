# V4 development cutoff transfer audit 003

**Failed on development machines.** No method transferred its cutoff within
both the 5% false-positive and 80% sensitivity limits. A high ranking score
on a particular machine does not tell us where to set an alert. Fan 02
illustrates this well. Its V4 AUC reached .949 in the primary run, yet
the transferred cutoff caught only 32.2% of faults.

| Method | Macro false alarms | Macro sensitivity | Units above 5% false alarms |
| --- | ---: | ---: | ---: |
| V4 | 5.83% | 36.90% | 2/6 |
| Median profile L1 | 6.02% | 48.43% | 3/6 |
| RMS | 5.71% | 48.67% | 1/6 |

Each entry below shows the percentage of healthy queries flagged followed
by the percentage of abnormal queries detected.

| Unit | V4 | Median profile L1 | RMS |
| --- | ---: | ---: | ---: |
| Fan 00 | 22.22 / 22.6 | 14.44 / 28.4 | 0 / 38.0 |
| Fan 02 | 0.93 / 32.2 | 0 / 32.4 | 3.70 / 28.0 |
| Fan 04 | 5.93 / 5.8 | 1.11 / 14.0 | 0 / 69.0 |
| Pump 00 | 0.19 / 51.0 | 14.81 / 88.2 | 0 / 67.0 |
| Pump 02 | 4.26 / 38.4 | 0.19 / 39.8 | 3.70 / 57.0 |
| Pump 04 | 1.48 / 71.4 | 5.56 / 87.8 | 26.85 / 33.0 |

## Reproduction and interpretation

Set `$env:OPENBLAS_NUM_THREADS=1` and run
`uv run python -m experiments.v4.thresholds`. See the
[registry](../../experiments/v4/thresholds.json) for all 18 cutoffs, code
hashes, base revision, conditional intervals and machine-level results.

Each fold chooses a single cutoff on the other five machines to keep
macro false alarms at or below 5%. The excluded machine retains its five
healthy references per draw. Its queries never enter cutoff fitting for
that fold. All three methods used identical queries and five draws. The
RMS control ignores the references. All V4 and RMS cutoffs matched the
[primary run](v4-development.md) exactly.

The development units had already informed earlier experiments. Their
overlapping calibration sets mean machine bootstrap intervals describe
variation conditional on these cutoffs and omit uncertainty from refitting.
The two personalized methods require healthy references and cannot count
toward zero-shot validation. No confirmation machines were opened.
Investigate calibration from additional healthy sessions spanning different
loads before enabling alerts. Avoid displaying these scores as fault
probabilities.
