# Phase 2.1 event corrections

The historical 152/1,296 result came from the personalized FFT detector
in `shape.py`. It uses 32 ms frames every 8 ms. The neural and Mel tests
use 64 ms frames every 32 ms. Confusing the two would attribute model-free
misses to autoencoder patching. Replaying every original decision reproduced
152 matches and the original false-positive counts. There are 48 independent
background paths across six development folds. Most rows reuse a background.

## Fix 4. Missing injected signal rejected

Random seed 42 selected 20 positive rows without replacement. Each mixed
waveform was written as channel zero of a temporary float WAV, with the clean
waveform on channel one. The production decoder read back both channels
exactly at 16 kHz. Production features matched in-memory features. The
smallest peak absolute log-Mel difference within annotated time and filter
support was 0.487. Outside touching times, the largest was 0.000000954.
The detection system can still miss visible changes.

## Fix 5. Energy limitation partly supported

The original dB label is 20 log10 of background RMS divided by added signal
RMS over the active interval, all frequencies. Higher labels mean quieter
events. For each row take the separate DC-centered injected and clean
log-power Mel spectra. Exponentiate, remove the numerical epsilon and sum
nonnegative power over frames and triangular filters intersecting the
annotation. The new ratio is 10 log10 of injected over background power.
This convention reverses the original sign. It includes background in
partially occupied windows. Mel weighting differs from raw acoustic power.

Of 1,296 events, 802 fell below the predeclared 0 dB floor. They remain
visible in the raw counts. The old detector matched 72/802 there and 80/494
above or at the floor. Some weak events remain detectable. The floor is an
analysis convention, not a physical audibility limit.

![Matched fraction and clean false alarm tradeoff](../../experiments/phase-2.1/event-audit.png)

## Fix 6. Resolution constraint supported for Mel only

The historical rule assigns at most one prediction at temporal IoU >= 0.5.
The oracle marks every frame touching the annotation, merges overlapping
patch predictions by frame count, then uses the outer window edges. For
each tone, sweep and burst (144 examples per duration and type), IoU was
0.400 at 64 ms, 0.727 at 256 ms and 0.914 at 1,024 ms. This oracle is
specific to touching frames. A detector selecting fewer frames could
produce a tighter estimate. Only the 64 ms broadband bursts use a 100 ms
absolute onset tolerance. All other cases retain the original rule.
Onset tolerance recovered one personalized Mel detection at p99 and none
for the original FFT detector. It does not explain the historical deficit.

## Fixes 7 and 10. Threshold tradeoff supported

The FFT detector standardizes peak and mean spectral differences against
ten personal normals by median and scaled MAD. The historical trigger was
strictly above the 39th smallest maximum from 40 separate healthy clips per
unit. Tracking continues to half the trigger. Across 240 calibration clips,
the median of per-clip median scores was 0.385. Clip maxima ranged from
0.454 to 19.562 with median 5.024 and p95 12.034. These are standardized
spectral differences, not network residuals.

The frozen new threshold is the 99th percentile of healthy clip maxima.
The personal Mel control uses the same 10/40 split with absolute deviation
from each bin median divided by 1.4826 MAD (floor 0.001). Source Mel matches
the detection floor, using 648 source normals, unscaled MAD (floor 1e-6)
and 216 independent validation normals per fold. No test or injected
recording calibrates a detector.

| Detector | IoU-only matches, all | Revised matches, all | At least 0 dB / 494 | Below noise floor / 802 | Clean alarms/min | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FFT historical | 152 | 152 | 80 | 72 | 0.625 | .252 |
| FFT p99 | 123 | 123 | 57 | 66 | 0.500 | .190 |
| Personal Mel p99 | 179 | 180 | 115 | 65 | 2.625 | .242 |
| Source Mel p99 | 53 | 53 | 49 | 4 | 0.500 | .152 |

F1 excludes below-floor rows and includes false predictions on positive
clips and both clean and hum controls. Clean alarm rates use eight minutes
of original negatives. The historical all-row F1 remains .190. Moving
FFT from p99 to p50 raises above-floor recall from .115 to .526 but
increases clean alerts to 12.25/min. The operating point stays at p99.

## Fix 8. Unscored Mel tail rejected

Full windows at starts 0 through 272 cover frames 0 through 303. The
existing implementation also starts a padded patch at 288, covering
304 through 310 and excluding padding in localization. Zero events touch
the hypothetical uncovered region. New `aligned_patches` replaces the
padded final start with 279 for 311 frames. All 19 patches then use
recorded frames. Use with `merge_patches` for overlap normalization.
Legacy training and scores are preserved. The 16 ms waveform remainder
beyond the last complete FFT is separate from patch coverage.

## Fix 9. Reduced spill with limited activation

Original playback remains the default. The optional `gated_playback` blends
in personal subtraction only inside detected intervals, with five millisecond
internal fades. Detection uses the 64-bin personal Mel p99 rule above and
never consults truth. The same windows gate both 64- and 128-bin masks.
Across the original 48 positive playback fixtures, only nine activated
the gate. Worst injected-stem energy outside truth as a fraction of total
processed stem energy went from 1.824% and 2.394% to zero respectively.
The median relative norm of background modifications outside truth fell
from .309 and .295 to zero. These results include unchanged playback.
Zero measured spill does not establish that listening improved.

## Reproduce

From the repository root run the following after generating the historical
shape and playback fixtures. The probes use CPU only.

```powershell
uv run python tools/research/event_audit.py
uv run python tools/research/event_source.py
uv run python tools/research/event_gate.py
uv run python tools/research/event_report.py
uv run python -m pytest -q ml/tests/test_event_audit.py
```

The [raw results directory](../../experiments/phase-2.1) contains event-
prefixed diagnostics, oracle, calibration, sweep, source, source-peaks,
gate, bins and summary CSVs. The sweep retains below-floor outcomes for
audit. For new models use `event_audit.evaluate_model` with a function
mapping unstandardized log-Mel to a nonnegative heatmap and thresholds
frozen from validation. Never recalibrate on the injected examples.

For architecture comparisons, [matched localization](phase-2.1-localization.md)
uses a separate p99 threshold after excluding 24 selection proxy clips from
the 216 validation clips. This changes source MAD to 50/494 matches above
the floor. The broader 216-clip diagnostic sweep remains available.
