# Personal healthy banks across three inspected folds

Replacing the source bank with ten healthy recordings raised mean AUC
on pump id_04 from 0.084 to 0.991. The same change on pump id_02 reduced
AUC from 0.926 to 0.771. A universal enrollment benefit is unsupported.

## Method

For each machine type and held-out development unit, use screen.roles to
verify the frozen Attempt 4 manifest and select 32 normal source recordings
from each other ID. Fit per-band mean and standard deviation exclusively
on these 64 recordings, and retain that transformation for every bank.
Average each 64-band standardized log Mel spectrogram over time. Score a
recording by its mean Euclidean distance to the three nearest bank vectors.
No network, checkpoint, score fitting or test calibration is required.

Use all 64 source vectors for zero-shot. For personal banks use only the
first 5 or 10 healthy target vectors in each frozen draw (0 through 4).
The implementation checks rank, uniqueness, target unit, normal labels
and test disjointness. Each comparison reuses exactly 108 normal and 100
abnormal target tests. No DCASE data or id_06 files enter this evaluation.

## AUC and standardized partial AUC through FPR 0.10

Each cell shows AUC / pAUC, averaged over draws for personalized methods.
The final column gives the observed 10-clip AUC range over all five draws.

| Unit | Zero-shot | 5 clips | 10 clips | 10-clip range |
| --- | --- | --- | --- | --- |
| Fan 00 | .610 / .564 | .595 / .510 | .616 / .512 | .591 to .641 |
| Fan 02 | .676 / .606 | .971 / .851 | .971 / .852 | .967 to .975 |
| Fan 04 | .672 / .748 | .932 / .734 | .950 / .772 | .920 to .972 |
| Pump 00 | .957 / .924 | .966 / .929 | .982 / .945 | .976 to .989 |
| Pump 02 | .926 / .767 | .788 / .767 | .771 / .770 | .674 to .906 |
| Pump 04 | .084 / .474 | .984 / .936 | .991 / .961 | .977 to .999 |

Fan 00 and pump 02 miss the provisional 0.85 personalized AUC target at both
bank sizes. Fan 04 gains AUC with five clips while low-FPR performance
falls. Ten clips require 2,560 bytes for FP32 vectors, excluding source
statistics and feature extraction. A small bank may miss operating states.
The switch also changes bank size. Next compare size-matched source banks
and personal banks stratified by operating mode. Keep abnormal or uncertain
recordings out of enrollment.

Draws reuse test clips and can overlap in references. Their range measures
sensitivity to enrollment selection and cannot serve as a confidence
interval on future appliances. These folds have informed previous research.
Personalization requires access to the target machine and cannot satisfy
the zero-shot gate.

## Reproduce

From repository root in PowerShell, run the following to regenerate the
[66 per-fold and per-draw rows](../../experiments/phase-2/personal-folds.csv).

~~~powershell
$env:OPENBLAS_NUM_THREADS=1
$env:OMP_NUM_THREADS=1
.venv/Scripts/python.exe tools/research/personal_folds.py
~~~

## Equal-size source bank comparison

The [matched control](../../experiments/phase-2/matched-banks.csv) draws
five references without replacement per source ID from its 32 screen
training clips using seeds 42 through 46. Compare these ten vectors to the
ten personal vectors in the five existing draws. Replayed all 30 personal
AUCs. Each interval averages the five paired differences within each of
2,000 recording bootstraps, with shared resampling across draws, stratified
by label. These intervals condition on the chosen draws and units. They
exclude between-unit variance and do not adjust for multiple comparisons.

| Unit | Source 10 | Personal 10 | Paired change and 95% interval |
|---|---:|---:|---:|
| Fan 00 | .606 | .616 | +.010 [-.097,.118] |
| Fan 02 | .652 | .971 | +.319 [.239,.405] |
| Fan 04 | .643 | .950 | +.307 [.221,.398] |
| Pump 00 | .965 | .982 | +.017 [.006,.030] |
| Pump 02 | .891 | .771 | -.121 [-.189,-.055] |
| Pump 04 | .175 | .991 | +.816 [.758,.867] |

Bank size alone does not explain the pump 02 regression or pump 04 gain.
Compare coverage of operating modes in future enrollment sessions.
Run python tools/research/matched_banks.py after personal_folds.py.
