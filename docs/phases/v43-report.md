# PulseCheck V4.3 development decision

Use the new enrollment, signed history, version restoration and listening
controls for research. Keep the five-reference personal monitor, raw top-5%
score and visible comparability warnings. Keep event markers experimental.
Do not deploy either new threshold policy as fault detection.

| 100 draws | ROC AUC | False alarms | Misses | Worst recall |
|---|---:|---:|---:|---:|
| V4.1 M12 | .91857 | 5.81% | 45.13% | 23.69% |
| V4.2 E_C_mean | .94689 | 5.15% | 36.13% | 19.44% |
| V4.3 C4 | .94689 | 4.22% | 40.38% | 14.31% |
| V4.3 C7 | .93396 | 4.47% | 39.32% | 25.47% |

Only the macro false-alarm and specificity targets passed for C4 and C7.
The paired C4 false alarm change was -0.92 percentage points (95% interval
-1.33 to -0.53), with misses up 4.25 points (+1.88 to +6.64). Worst C4 false
alarms reached 6.83%. Family-specific harms remain. C7's intervals cross zero.
Ranking, worst AUC, recall and miss targets remain unmet. These are inspected
development units. Phase 1 remains open.

The application's first-bank score AUC was .78852. Synthetic event F1 rose
from .4274 to .5665. Precision .5841 and recall .5500 miss the event targets.
Frequency overlap worsened. All injected clicks and impulses were missed.
No mechanical diagnosis, physical localization or safety conclusion follows.

[Baseline](../v43/baseline.md) · [architecture](../v43/architecture.md) ·
[bug audit](../v43/bug-audit.md) · [calibration](../v43/calibration.md) ·
[tables](../v43/tables.md) · [fan 00](../v43/fan-id-00-analysis.md) ·
[localization](../v43/localization.md) · [recording stress](../v43/recording-robustness.md) ·
[validation](../v43/validation.md) · [ledger](../v43/experiment-log.md) ·
[local Qwen](../v43/local-qwen.md) · [schema](../v43/dataset-schema.md) ·
[backlog](../v43/research-backlog.md)

![Development diagnostics](../v43/diagnostics.png)

![Synthetic missed impulse and simultaneous events](../v43/examples.png)
