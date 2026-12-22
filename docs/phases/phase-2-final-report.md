# PulseCheck exploratory research report | 19 December 2026

**Retain V2 as the lower-cost control. Test a personalized spectral reference
for detection. Withhold automatic event and diagnosis claims.** We can
produce synchronized audio, maps and estimated regions. We cannot reliably
identify or enhance an unusual event on this evidence.

Phase 1 remains open under option (c). The [V2 replay](phase-1-checkpoints.md)
reproduced fan .337 and pump .358 AUC on previously inspected id_06.
No screen candidate passed the development rule. No fresh unit was scored.
All following findings are exploratory. See the [protocol](phase-2-protocol.md),
[reference studies](phase-2-research.md) and [architecture](phase-2-architecture.md).

The [extension log](phase-2-extension.md) records additional training,
deployment and listening checks. The [matrix protocol](phase-2-matrix-plan.md)
specifies the longer runs. A completed screen does not imply completed
replication. No development unit can substitute for fresh confirmation.

## Detection

The [full-source comparison](phase-2-full-report.md) checks the sensitivity
of these findings to training budget on id_04. Read it alongside the screen.

64 short training runs covered 16 configurations on id_04 and repeated the
two reference architectures across three folds and three seeds. These are
four-epoch screens on 64 training normals per fold. Historical V2 had a
larger training set and longer optimization. Only the retrained controls
support direct architecture comparisons. Each fold has 208 test recordings.

| Mean AUC over seeds | Fan 00 | Fan 02 | Fan 04 | Pump 00 | Pump 02 | Pump 04 | Macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 | .610 | .641 | .888 | .792 | .642 | .281 | .642 |
| V3.1 | .596 | .597 | .868 | .789 | .544 | .195 | .598 |

Both miss .75 macro and .65 worst-unit targets. Severe inversion persists.
The [encoder probes](phase-2-receptive.md) found fewer inactive channels
and lower channel correlation in V3.1. Its effective central frequency
span covered a smaller fraction of the Mel axis. V3.1 won only four of
18 matched AUC comparisons.
The [robustness check](phase-2-robust.md) found larger white-noise AUC
changes for V3.1. Pump stayed below .30 on both under gain and noise
perturbations. Active channels alone did not resolve the problem.
Reference mismatch is consistent with [earlier findings](attempt4/results.md).
The design cannot isolate identity from operating conditions.
The [68-run audit](phase-2-audit.md) reproduced all AUCs. With thresholds
from source validation, 66 runs exceeded 10% false positives. Every normal
fan id_04 clip triggered the full V3.1 model. The screen macro AUC sample
SD across three seeds was .018 for V2 and .041 for V3.1.

[All controls, costs and paired intervals](../../experiments/phase-2/comparison.csv)
and [per-run metrics](../../experiments/phase-2/metrics.csv) include losses,
band scores, zero fractions, seeds and McClish pAUC through FPR .1.
Bootstrap intervals resample recordings within each type and class 2,000
times using identical draws per method. They condition on seed 42 and
id_04, ignore possible session dependence and have no multiplicity correction.

![AUC and paired effects](../../experiments/phase-2/effects.png)

![ROC and scores](../../experiments/phase-2/roc.png)

- **Regression on this screen.** Moving from 64 to 128 bins reduced macro
  AUC by .062 (95% interval -.086 to -.041). Doubling FFT length then
  increased fan AUC but reduced pump AUC. Halving hop repeated that tradeoff.
  See [filter support and normalization](phase-2-features.md).
- **Inconclusive.** BatchNorm moved V2.1 macro from .518 to .550 and the
  spatial model from .528 to .540. GroupNorm reached .491. Widening the
  BatchNorm encoder raised .550 to .554. Adding the eight-channel bottleneck
  reduced .554 to .540. There is no evidence of consistently better anomaly
  separation. Of 2, 4, 8 and 16 projected channels, 16 led at .569.
- **No useful generalization gain.** Five and seven frequency taps scored
  .535 and .538. Dilation led at .585 but scored only .307 on pumps.
  V2 achieved .580 at 7.37M MACs versus V3.1 at 27.16M per patch.
  The lightweight control reached .559. No architecture merits promotion.
- **Scoring.** [Valid-frame scoring](../../experiments/phase-2/scoring.csv)
  averaged .5602 for merged error versus .5601 legacy over both types and
  references. Peak, percentile and top-k did not materially help. Across
  seeds and folds the lower Mel third led V2 at .650 versus .642 mean.
  On id_04 seed 42 V2 low/middle/high scored .946/.735/.593 on fans and
  .159/.323/.397 on pumps. V3.1 scored .895/.739/.627 and .186/.241/.426.
  Band selection cannot rescue the pump result.

## Personalized detection

[Ten healthy clips](phase-2-enrollment.md) gave 64-bin spectral nearest
neighbors .950 fan and .991 pump mean AUC across five draws versus .672
and .084 with source references. The 128-bin equivalents were .948 and
.996. Both exceed .85 on these two inspected assets only. This comparison
bypasses the neural network. Decoder bias adaptation and equal fusion
performed poorly. The reference effect warrants independent validation.
Enrollment cannot satisfy the zero-shot gate.

The [six-unit replication](phase-2-personal-folds.md) changes the practical
recommendation. Ten personal clips achieved .880 macro AUC, yet fan 00
reached only .616 and pump 02 .771. Even with matched bank size, pump 02
lost .121 AUC and pump 04 gained .816. [Normalization controls](phase-2-normalization.md)
did not remove this instability. The [operating-point experiment](phase-2-operating.md)
used an additional 40 personal calibration recordings. At a nominal 10%
alert rate it produced 12.13% false positives and 72.63% sensitivity.
Fan 00 sensitivity was 28.4%. Withhold automated alerts.
In [100 independent final-layer fits](phase-2-decoder-fit.md), even the
best pump result stayed below .279. A few decoder updates cannot be
recommended as an alternative to collecting representative references.

## Localization and listening

[Event rows](../../experiments/phase-2/events.csv) and
[aggregates](../../experiments/phase-2/localization.csv) cover 48 positive
injections on six backgrounds plus 12 negative controls per model.
Three draws pair 0/10/20 dB with different backgrounds and seeds, so effects
of amplitude and background are confounded. Real anomalous clips have no
event labels and are excluded. See [matching rules](phase-2-localization.md).

| Model | Fixed z=6 F1 | Source calibrated F1 | Control false alarms/min after calibration | Median target/background change |
|---|---:|---:|---:|---:|
| Historical V2 | .021 | .000 | 3 | +.05 dB |
| Matched V2 | .025 | .028 | 30 | -.18 dB |
| V3.1 | .028 | .037 | 14 | -.23 dB |

After observing excessive false alarms, we explored the 95th percentile
of healthy validation clip maxima. The same validation clips fit residual
statistics and that threshold. Initial results are retained. This is a
sensitivity check. No threshold was fitted to test anomalies.

V3.1 produced fewer false positives but only four temporal matches versus
five for matched V2. Neither matched any short click. At fixed z, median
temporal IoU was .158 for both, frequency IoU .011 versus .078. After
calibration both medians were zero. More Mel bins alone raised V2 event
F1 to .123, without a reliable frequency benefit. Median time mass inside
injections was .141 versus .146 for matched V2 and V3.1. Clean triggers
and broad residuals undermine interpretation. Across 16 dependent screens,
macro AUC and event F1 had descriptive Pearson r of -.11. The best F1
was .137 and every median temporal IoU was zero. [Personal calibration](phase-2-personal-events.md)
raised V3.1 to .300 fan and .171 pump but worsened V2 fan false alarms.
No method met .70 F1 or .50 median IoU. Minimum detectable duration and
amplitude remain unknown.

[Enhancement](phase-2-audio-enhancement.md) achieved +7.16 dB with a known
idealized two-tone mask at strength .65. With learned maps, applying each
mixture mask separately to the known signal and background gave the weak
ratios above. This measures selectivity, not audibility. No listening winner
or optimal strength is established. Masking can emphasize interference and
introduce artifacts. Keep original playback primary and enhancement optional.
The [crossed event test](phase-2-crossed.md) varied duration and level
independently. A personalized spectral peak rule matched 63 of 432 events,
all at 0 dB. None matched at 10 or 20 dB. [Local pooling](phase-2-sustained.md)
reduced F1 from .199 to .128. These models used separate calibration and
reference recordings. Their fixtures differ from the neural screen.

The local dashboard rendered all three panels in headless Chrome. Human
listening reliability, audio switching on devices and perceived distortion
remain untested.
See the [paired error examples](phase-2-examples.md) and
[playback comparison](phase-2-playback.md). Personalized subtraction
improved median target-to-background ratios by .62 to .75 dB but increased
spill outside the annotated interval. Bandpass filtering lost ground.
Keep the unmodified recording as the default.

## Deployment and next decisions

[CPU timings](phase-2-deployment.md) on this Windows VM were 39.65/51.44 ms
per ten-second V2/V3.1 clip, including 1.09/1.28 ms localization and
20.60/19.02 ms enhancement. Both weight sets are below 5 MB. Simulated
weight rounding lost at most .000185 AUC. Actual oneDNN INT8 inference
exposed [native transpose errors](phase-2-int8-probe.md). A tested
polyphase alternative limited the observed drop to .00602 at higher CPU
latency than FP32. [Browser trials](phase-2-export.md) verified WASM and
WebGPU execution on the VM and muted WAV playback. All eight ONNX graphs
passed checker validation. FP32 preserved CPU AUC. Physical phone and laptop
measurements remain unavailable. [Two-pass processing](phase-2-streaming.md)
reduced traced memory, at the cost of a slower replayable input path.
Neither model is cleared for use.

1. Collect disjoint healthy enrollment, calibration and test sessions across
   loads, microphones and appliances. Compare five versus ten references.
   Keep DCASE sealed until an eligible zero-shot method is frozen.
2. Obtain independent time and frequency annotations with nuisance labels.
   Cross duration and amplitude on each background. Compare a separate
   local spectral reference detector with residual maps. A hybrid remains
   a hypothesis. Repeat the full-source comparison across more seeds and units.
3. Test blind, level-matched listening against raw controls. Measure false
   alarms, distortion and listener agreement before exposing highlights.
   Validate real quantized runtimes, device memory and latency.
4. Show owners repeatable recordings, baseline context and uncertainty first.
   Keep rankings, z scores and unvalidated labels internal. See the output
   contract in the protocol. This work provides no mechanical diagnosis.

The [human study protocol](phase-2-human-study.md) separates the 24-clip
blinded pilot from synthetic benchmarks. Human labels, listener judgments,
physical device evidence and a qualifying zero-shot candidate are still
needed. No release or remote CI is claimed.
