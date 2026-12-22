# V4 clean reference controls 004

**None met the operating targets.** The envelope had the strongest average
and worst-machine ranking of the three controls. Relative RMS detected more
faults but also gave more false alarms. The highest individual machine
false alarm rate exceeded 20% for every method.

| Control | Macro AUC | Fan AUC | Pump AUC | Worst AUC | False alarms | Missed faults |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Median envelope | .8867 | .9053 | .8681 | .7771 | 6.54% | 49.67% |
| Nearest Welch | .8726 | .8201 | .9252 | .6221 | 5.56% | 56.47% |
| Relative RMS | .8694 | .9353 | .8036 | .6573 | 7.31% | 46.43% |

Set `$env:OPENBLAS_NUM_THREADS=1` and run
`uv run python -m experiments.v4.controls`. See the
[registry](../../experiments/v4/controls.json) for base commit, source hashes,
individual units, cutoffs, conditional intervals and timing.

This extends the [feature screen](v4-features.md) to five clean draws of five
healthy ten-second references. Draw zero reproduced .8991 envelope, .8795
nearest Welch and .8881 relative RMS macro AUC. Relative RMS measures absolute
dB distance from the reference median. The earlier [threshold audit](v4-thresholds.md)
used raw query RMS for its reference-free control. Each comparison here uses
1,248 queries on the same six development machines with no extra quality
exclusions. Every reference bank and its query set were checked for duplicate
audio. Each cutoff was calibrated for at most 5% macro false alarms on the
other five units.

Whole-machine bootstrap 95% AUC intervals were .831-.943 for envelope,
.763-.972 for nearest Welch and .778-.953 for relative RMS. The data were
already used in the screen. Results are exploratory and do not establish
independent superiority, field performance or deployment readiness.
