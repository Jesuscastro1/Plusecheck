# Signed event localization

## Decision

Retain V4.3 as an experimental listening and review aid. On the fixed synthetic
evaluation it found 13 additional target regions and emitted 28 fewer unmatched
boxes than V4.2. It missed every injected click and broadband impulse. It also
highlighted many nuisance controls. Do not infer a machine fault, component
location or calibrated probability from these markers.

## Detector and listening

A controlled map with two simultaneous bands confirmed that the legacy temporal
grouping reports only one region. The V4.0 tag and V4.2 base share identical
personal.py and melspec.py, so both controls use the retained _events function.
V4.3 keeps the application score separate. Per Mel band the score map is the
absolute difference in dB divided by max(1.4826 MAD, 2 dB) around the reference
median. Frame centers are 32 ms + 32 ms times the frame index. A frame covers
64 ms. The 16 kHz unpadded analysis drops an incomplete final hop, which may
hide the last 0 to 31.94 ms. The Mel centers stop below Nyquist. Midpoint box
boundaries extend to 20 and 8000 Hz at the edges. Mel bandwidth grows with
frequency. A peak is the strongest Mel deviation, not a frequency estimator.

Grow signed seeds at z >= 6 through cells at z >= 4 of the same direction.
Eight neighbors allow diagonal sweeps. Bridge one missing frame in the same
band unless its change reverses direction. One-frame events require at least
three bands or z >= 10. Strong broadband impulses can survive without temporal
persistence. Narrow runs, broad runs and short wide impulses receive descriptive
labels. Four regularly spaced onsets in the same peak bin and direction support
a repetition period. The time tolerance is the larger of one hop and 10% of
period. Integrated evidence sums deviation cells times seconds per hop. Wider
events get more votes. Uncertainty fields describe spectral and temporal
resolution, not confidence intervals. Connected paths can still merge tones
crossing in one direction. Repetition remains sensitive to bin jitter.

Preview checks the waveform digest and selects positive residuals within the
specified box. The existing Mel projection, smoothed mask, padded periodic Hann
weighted overlap-add and peak limiter attenuate other energy. The result is a
copy with context and short boundary fades. Intensity zero returns a faded
excerpt. Missing energy cannot be restored this way. Compare with a reference
in the same mode, without assuming synchronized recordings. A rectangular
filter can pass unrelated content inside the same region. Listening aid only.

## Reproduction and protocol

Run python -m experiments.v43.localization from the checkout root. See
[development](../../experiments/v43/localization/development.json) and
[evaluation](../../experiments/v43/localization/evaluation.json) for seeds,
source hashes, input digests, base revision, runtimes and complete per-category,
duration and strength metrics. Each split contains five independent reference
signals plus 112 five-second clips, 120 target boxes and 40 negative clips.
The development generator uses seed 430119, tones 950 to 1580 Hz, short/long
45/550 ms, impulse 12/28 ms and nominal -9/+8 dB against the noise component.
Evaluation uses seed 432937, 1660 to 2300 Hz, 75/910 ms, 9/24 ms and -6/+4 dB.
Each injected component uses that nominal level. Missing components suppress
82% or 100% of the 730 Hz reference tone with fresh noise and tapered edges.
The known carrier, boundary placements, suppression levels and generator code
are shared. These are parameter and seed holdouts within one simulation family.
Simulations are independent of detector output. No machine recordings were used.

Approximate tone boxes allow +/-50 Hz around the injection, impulses span
Nyquist and sweeps cover their excursion. A sweep or noise burst has no unique
peak and is excluded from peak error. One-to-one Hungarian matching maximizes
eligible match count, then rectangular time-frequency IoU. Both time and
frequency IoU must be at least 0.05. This lenient gate admits short impulses
against a full window and is unsuitable as a high-precision claim. Direction
is not scored in this geometric metric. Errors and overlaps average over
matched boxes, so comparisons depend on which events matched. Controls include
movement, interference, low amplitude and gain changes, bypassing application QC
for all detectors. A highlight of a nuisance can be a genuine acoustic change.

| Detector | TP/FP/FN | Precision | Recall | F1 | Time IoU | Hz IoU | TF IoU | False/min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V4.0 and V4.2 | 53/75/67 | .4141 | .4417 | .4274 | .7462 | .5627 | .4483 | 8.04 |
| V4.1 audit fusion | 3/103/117 | .0283 | .0250 | .0266 | .1803 | .0589 | .0109 | 11.04 |
| V4.3 | 66/47/54 | .5841 | .5500 | .5665 | .8347 | .5409 | .4608 | 5.04 |

| Detector | Onset MAE ms | Offset MAE ms | Peak MAE Hz | Controls highlighted | Control false/min |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4.0 and V4.2 | 62.33 | 58.79 | 21.67 | 72.5% | 18.3 |
| V4.1 audit fusion | 3398.52 | 667.48 | 1088.91 | 80% | 9.6 |
| V4.3 | 25.76 | 19.00 | 25.89 | 70% | 14.1 |

V4.3 highlighted 0/8 unchanged controls, 4/8 gain controls and every movement,
interference and quiet control. F1 reached 1.0 for tones, gradual changes and
missing components, .8571 for simultaneous tones and sweeps, .8293 for harmonics
and .9333 for modulation. The 32 missed clicks and 8 missed broadband impulses
motivate a separately validated high-time-resolution transient path. Frequency
overlap and peak error regressed despite timing improvements. The V4.1 fusion
uses a global reference power that struggles on this persistent carrier.

The development hypothesis was that signed support and hysteresis suppress
isolated noise without collapsing concurrent tones. Development F1 was .3798,
versus .2519 legacy, .3557 four-neighbor, .3478 without gap bridging and .2828
without hysteresis. A per-band adaptive seed cutoff of max(6, median query z + 4)
reached .4918 but can normalize away continuous changes. Keep experimental and
require new held-out evidence before adoption. No additional morphological
opening was applied because eroding a single hop can remove impulses. The
[Pooled score screen](pooling.md) uses development clips only.
