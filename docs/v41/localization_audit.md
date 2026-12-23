# Independent localization challenge

**Regression. Keep the frozen fusion detector experimental.** Fusion
highlighted 60 of 60 healthy MIMII development excerpts. It marked nearly
the entire recording, making it hard to tell where to listen. The V4
detector highlighted 23 excerpts and also needs field validation. A highlight
does not prove a mechanical fault. These are normal-labeled recordings without
time annotations, so highlight counts are not fault false-positive rates.

| Paired injection metric | V4 | Fusion |
| --- | ---: | ---: |
| Matched events out of 324 | 201 | 115 |
| Precision | .791 | .314 |
| Recall | .620 | .355 |
| Event F1 | .696 | .333 |
| Time overlap among matches | .731 | .792 |
| Band overlap among matches | .519 | .576 |
| White background F1 | .664 | .796 |
| Colored background F1 | .725 | .000 |
| 35 ms F1 | .478 | .320 |
| 180 ms F1 | .848 | .316 |
| 650 ms F1 | .740 | .363 |
| -6 dB F1 | .395 | .117 |
| +3 dB F1 | .840 | .402 |
| +12 dB F1 | .787 | .450 |

The spectral trigger assumes white background power. With colored noise it
highlighted all six clean clips and 97.12% of their duration on average.
Neither detector highlighted any of the six unmodified white clips. Higher
overlap among fusion matches reflects a smaller, different subset of events.

## Protocol and reproducibility

Run `uv run python -m experiments.v41.localization_audit`. The
[results](../../experiments/v41/localization_audit.json) include detector hashes,
group metrics and the real controls. Seed 411290 produced five reference and
six distinct query backgrounds per type. Colored noise used a first-order
filter with coefficient .84. Background RMS was .01. On each background
inject one random-position tapered tone, chirp or broadband burst for each
duration and active-window signal-to-noise setting. Both methods see identical
mixtures. Use unchanged V4 mel events and the frozen energy plus 1024-bin
FFT fusion path. Match greedily at temporal IoU >= .5. Tone band tolerance
is 100 Hz per side. Other bands describe nominal sweep or noise bandwidth.

Only 12 backgrounds underlie these 324 conditions. Real controls use first
five seconds, five healthy references from draw zero and ten sorted normal
queries per development machine. The synthetic event scores cannot establish
real fault localization. Obtain independent timestamped field annotations.
