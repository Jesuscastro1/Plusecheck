# Personalized alerts at a nominal 10% false alarm rate

Across the six inspected development units, the mean false positive rate
was **12.13%** and sensitivity was **72.63%**. In 18 of 30 unit-draw
combinations the observed false positive rate exceeded 10%. The largest
practical concern is fan 00, where every draw exceeded 10% and the
detector missed more than two thirds of abnormal clips on average.

## Frozen rule

Use the [64-band spectral neighbor detector](phase-2-personal-folds.md).
Compute source scaling from 64 other-unit training normals. On each of
the five existing draws use ranks 0 through 9 as the reference bank and
ranks 10 through 49 as separate calibration normals. Thus this operating
rule requires **50 healthy target recordings**, even though only ten
remain in the bank. Score a recording by the mean Euclidean distance to
its three nearest references.

For 40 calibration scores and alpha 0.10, take the 37th smallest score
(ceiling of 41 times 0.90). Alert only for a strictly larger score.
All five thresholds are computed before scoring that unit's test set.
Reference and calibration clips are unique within each draw and come
from target training normals. Only target test_seen clips are evaluated.
All 30 test AUCs matched the previous ten-clip ranking results. There
was no tuning of this rule and no DCASE access.

If the 40 calibration normals and a future normal are exchangeable given
the reference bank and model, the new score is among the four largest
of 41 with probability at most 4/41 for a strict alert, allowing ties.
This marginal statement averages over calibration sets. It does not
bound the achieved rate for a particular threshold. Shifts in recording
conditions or serial dependencies can invalidate the assumption.

## Measured clip rates

Each row reports the mean and observed range across five draws on the
same 108 normal and 100 abnormal recordings. The overall means weight
units equally. Ranges describe enrollment variability.

| Unit | False positives (%) | Sensitivity (%) | Draws over 10% FPR |
| --- | ---: | ---: | ---: |
| Fan 00 | 17.96 (12.04-24.07) | 28.4 (18-38) | 5 |
| Fan 02 | 10.19 (3.70-17.59) | 79.0 (47-100) | 2 |
| Fan 04 | 10.00 (1.85-16.67) | 77.6 (22-100) | 2 |
| Pump 00 | 13.70 (7.41-17.59) | 96.0 (94-98) | 4 |
| Pump 02 | 12.59 (6.48-17.59) | 59.4 (57-66) | 4 |
| Pump 04 | 8.33 (2.78-13.89) | 95.4 (90-100) | 1 |

[All thresholds, counts and intervals](../../experiments/phase-2/operating.csv)
include two-sided 95% Clopper-Pearson intervals separately for each draw
and class. For example, fan 00 draw 0 flagged 26/108 normals (24.07%,
95% interval 16.37-33.25%) and 31/100 abnormal clips (31%, 22.13-41.03%).
These intervals condition on a fixed bank and threshold and assume
independent Bernoulli test outcomes within each class. Reusing test clips
and overlapping enrollment draws precludes treating the 30 rows as
independent replications. No simultaneous coverage or household-level
guarantee is implied.

Fan 04 reached mean ranking AUC 0.950 in the earlier study yet sensitivity
ranged from 22% to 100% with this rule. Before exposing alerts to users,
validate separately collected calibration and test sessions spanning
operating modes, including a realistic background shift. Do not infer
mechanical condition or safety from threshold crossings.

## Reproduce

After generating personal-folds.csv, run from repository root in PowerShell.

~~~powershell
$env:OPENBLAS_NUM_THREADS=1
$env:OMP_NUM_THREADS=1
.venv/Scripts/python.exe tools/research/operating.py
~~~
