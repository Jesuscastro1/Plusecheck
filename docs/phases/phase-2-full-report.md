# Full-source follow-up on inspected id_04

**Keep the zero-shot gate open.** Both models still invert pump rankings.
Increasing the training budget improved pump AUC and sharply reduced fan
AUC. No model should provide automatic alerts on these results.

The [registered control](phase-2-full-plan.md) used seed 42 and trained
on all eligible source normals (648 train and 216 validation per machine
type). All four runs hit 100 epochs. Selection used minimum validation MSE.
Each test covers the identical 108 normal and 100 abnormal recordings as
the short screen. [Reproduction commands](phase-2-protocol.md) and
[raw comparisons](../../experiments/phase-2/full-source.csv) include
configuration hashes, fit time and paired intervals.

| Model | Type | Best epoch | Validation MSE | AUC | pAUC | Change vs four epochs and 64 train clips |
|---|---|---:|---:|---:|---:|---:|
| V2 | Fan | 100 | .1834 | .632 | .562 | -.270 [-.334,-.208] |
| V3.1 | Fan | 100 | .2360 | .537 | .515 | -.329 [-.390,-.265] |
| V2 | Pump | 93 | .3604 | .393 | .475 | +.134 [.088,.183] |
| V3.1 | Pump | 98 | .3447 | .430 | .482 | +.216 [.143,.291] |

Macro AUC was .513 for V2 and .483 for V3.1. Comparing full runs directly,
V3.1 lost .095 on fan [-.146,-.041] and gained .037 on pump [-.030,.099].
The pump difference remains inconclusive. The 95% intervals condition on
the selected seed, units and fitted models. They assume recording-level
independence within classes. Multiple comparisons, repeated development
access and possible session dependence limit inference. Validation sets,
scaling statistics, training volume and duration changed together. The
experiment cannot identify the cause of the fan regression.

## Controlled event and enhancement tests

The two full models processed the same 48 injected events and 12 controls
as the matched screens. Per-bin residual scales and 95th percentile peak
thresholds now use 216 source validation clips. This also changes calibration
sample size. Neither network triggered on the two minutes of clean and hum
controls, yet V2 matched only two events and V3.1 none. Unmatched detections
on positive clips totaled 15 and 19. Event F1 was .062 and .000, respectively.
Both median time and frequency IoU were zero. Low false alarms alone cannot
establish useful localization.

| Model | Mask strength | Median target/background change dB | Target change dB | SI-SDR dB |
|---|---:|---:|---:|---:|
| V2 | .30 | +.043 | -2.55 | 34.75 |
| V2 | .65 | +.140 | -6.96 | 23.72 |
| V2 | .90 | +.281 | -12.45 | 15.46 |
| V3.1 | .30 | +.004 | -2.61 | 37.36 |
| V3.1 | .65 | -.006 | -7.18 | 26.07 |
| V3.1 | .90 | -.160 | -13.08 | 17.49 |

Use the mixture heatmap on the known target and background separately.
Gain compares their RMS ratio before and after masking. Target level is
measured before playback matching. Scale-invariant signal to distortion
ratio compares the filtered target to its projection onto the injected
component. It measures target deformation, excluding background. Stronger
masking lowered fidelity. The small ratio changes cannot establish better
audibility. Retain the original and start exploratory comparisons at .30.
Keep enhanced tracks out of detection and future reference banks.

See [all events](../../experiments/phase-2/full-events.csv) and
[paired settings](../../experiments/phase-2/strength.csv). Listening assets
remain local. The 22 full-source sets repeat screen examples with new models
and provide no additional independent samples. Independent listeners,
annotated recordings and additional machine identities are still needed.
