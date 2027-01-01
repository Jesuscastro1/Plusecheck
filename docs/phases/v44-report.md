# PulseCheck V4.4 engineering report

## Decision

Ship the stereo correction and the comparison and listening controls for research use. Keep the established application DSP. None of the 20 recording methods in the [comparison](../../experiments/v44/comparison.json) reached both 80% recall and under 5% false alarms. No new event candidate met the listening targets. Phase 1 remains open. Six previously inspected units cannot demonstrate performance on new equipment.

The branch feature/pulsecheck-v4.4 starts from feature/pulsecheck-v4.3 at b2728f8c3654f547a133ffe1516fa6aa16864167. [Recovery](../../HANDOFF_V44.md) and the [implementation log](../v44/implementation-log.md) identify the changes.

## What the user can inspect

V4.3 compared a query to a versioned personal baseline and showed a repeated median profile. The new research view adds the actual reference waveform on its own timeline, 1x/2x/4x zoom, a context button, duration and estimated peak frequency. Signed maps, frequency selection, separate event choices, repetition, earlier matches, filter strength, baseline history and condition advisories remain available. The reference is useful when energy decreases. A missing sound cannot be recovered from the query. No learned output is shown as a health or safety determination.

A valid right channel could disappear when the left was silent. Both the browser and the service now fall back to the right in that case, preserving the original policy otherwise. Three sample rates and opposite-phase controls passed. [Audit dispositions](../v44/bug-registry.md) separate confirmed defects, prior fixes, unresolved risks and hypotheses. The 90-item list has been triaged, not exhaustively reproduced.

## Evidence and comparability

All 1645 unique development sources matched the V4.3 manifest. Six units supplied 1248 queries. Enrollment sources stayed outside query bags. Session metadata was insufficient to prove acquisition independence. No protected confirmation data was accessed. Training windows inherit recording partitions. An outer held-out development unit is still a previously inspected unit.

[Generated tables](../v44/tables.md) and [diagnostic plots](../v44/diagnostics.png) separate recording classification from event recovery. Historical M12, C0, C4 and C7 are the frozen 100-bank results. The new reference experiments use the same query and five-reference draws, with an enrollment-only extension for fifteen. MIL has no enrollment dependency and uses one fixed model per configuration and target. The protocols support descriptive comparisons across families only. [Mathematics](../v44/mathematics.md) describes thresholds, masks and paired intervals.

Method | AUC | False alarms | Misses | Recall | Worst recall
---|---:|---:|---:|---:|---:
V4.1 M12 | .9186 | 5.81% | 45.13% | 54.87% | 23.69%
V4.2 E_C_mean | .9469 | 5.15% | 36.13% | 63.87% | 19.44%
V4.3 C4 | .9469 | 4.22% | 40.38% | 59.62% | 14.31%
V4.3 C7 | .9340 | 4.47% | 39.32% | 60.68% | 25.47%
V4.4 five-reference distance | .9063 | 7.40% | 52.62% | 47.38% | 10.11%
V4.4 five medoids of fifteen | .9190 | 7.38% | 46.77% | 53.23% | 21.05%
V4.4 top-three MIL | .6448 | 23.30% | 73.17% | 26.83% | 0%

The historical application DSP averaged .7885 AUC on one provisional bank with full coverage. Its event highlights are not operating-threshold predictions. A fault recall comparison for that interface is inapplicable. The new app retains that detector. No independent evidence justified learned fusion, so a combined recording score is unavailable.

## Failures that matter

- C4 had worst-unit AUC .8038, below .82. Its 5% oracle recall was 77.64%, already below target. Transfer reduced recall by another 18.02 points. Five enrollment recordings cannot provide a 5% false alarm guarantee.
- Five medoids raised recall over the matched five-reference control by 5.85 percentage points, or 12.35% relative. The exploratory six-machine paired bootstrap interval was +2.74 to +8.90 points. Fan mean recall rose from .316 to .381 and pump from .632 to .683. Fan 00 still had 37.92% false alarms. [Fan analysis](../v44/fan-id-00.md) explains the level and bank effects.
- [Thirteen MIL configurations](../v44/mil.md) included duration, pooling, seed, weighting, normalization and Mel controls. Top-three MIL missed every abnormal fan 00 recording and flagged 96.3% of healthy fan 02 recordings. Even the 128-bin CNN had 49.07% false alarms. [Calibration](../v44/calibration.md) improved some probability scores and worsened others. All eligible queries counted. There was no abstention.
- V4.3 missed all historical injected clicks and impacts. All 40 had spectral support but none crossed the strong seed. Adaptive components raised F1 from .5665 to .6377 at precision .7586 and recall .55. They lost seven of eight sustained reductions in the added challenge. [Tracking](../v44/connected-components.md) exposed ambiguous crossings. Swap counts need labeled trajectories.
- Adding high-band bursts raised recall to .725 and matched frequency IoU from .541 to .652, partly because matching full-band boxes favors this measure. Click and impulse IoU recall reached .50 and .625. Onset recall within 10 ms was .50 for each. Controls were highlighted 70% of the time against a 5% goal. The [new synthetic screen](../v44/transient-detection.md) found all strong single clicks but none of 15 weak ones and triggered on every door proxy. Noise impacts cannot establish cause.
- In the [prior condition stress tests](../v43/recording-robustness.md) a 12 dB gain increase warned on six of six probes. Noise warned on four and a 1% speed change on none. Those simulations do not establish robustness to different devices. The target VM is loud. Record on the client near the machine. HTTPS and host capability remain unverified.

## Engineering and next decision

[Performance measurements](../v44/performance.md) found median personal analysis times of 13.36 and 18.62 ms for ten- and fifteen-second inputs. The strongest attention window overlapped only 12 of 36 injected bursts. The CPU probes cannot establish mobile readiness. [Validation](../v44/validation.md) records the local checks and browser limitations. [Local Qwen](../v44/qwen-contributions.md) supplied a reviewed caution for the handoff. Its invalid code suggestions were rejected. No model produced reported metrics.

Use the [review form](../v44/annotation.md) to collect independent event marks across operating conditions. Prioritize sustained reductions, environmental transients and crossing tracks before combining evidence. Keep the Phase 1 gate intact. See [rejected approaches](../v44/rejected-approaches.md), [backlog](../v44/research-backlog.md), [architecture](../v44/architecture.md), [reproduction](../v44/reproduction.md) and [learning guide](../v44/learning-guide.md).
