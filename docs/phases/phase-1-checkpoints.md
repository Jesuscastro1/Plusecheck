# Frozen V2 replay, 2026-12-19

From the repository root in PowerShell, using the existing ML environment, run

```powershell
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
.venv\Scripts\python.exe -m pulsecheck_ml.evaluation.evaluate ml/artifacts/runs/20261217T044835071351Z_fan_fecf743ae97580a0 ml/artifacts/runs/20261217T050123987856Z_pump_fecf743ae97580a0 --manifest ml/data/manifests/splits-phase1.csv
```

The original split hash is `3d044154f3c1bb78ebda94cb6c5824006521a5c18576699e6ea14264e114bfc1`.
The newer default splits.csv differs. With `Get-ChildItem ml/artifacts/runs -Recurse -Filter best.pt | Get-FileHash`,
the repeat files (045458974401Z fan and 050700101486Z pump) matched the respective originals.

| Family | SHA-256 of best.pt | Max relative drift from stored scores |
|---|---|---:|
| fan | 837ee78fc80f25334296b94376f50a96cba969c4f5ef6ec3a29890c7a4ee2bfa | 2.695e-7 |
| pump | 463a2134b113e362d6d8388cfa7a6613810cc4c058518a2f4823631d1e79aae8 | 2.295e-7 |

CPU evaluation successfully loaded both original state dictionaries in eval mode
with the saved 32/64/8 architecture, 64 Mel features and train-normal statistics
from results.json. See ml/configs/ae_wide_gpu.yaml and ml/configs/features.yaml.
The evaluator checks the fit-split tag. This replay did not refit statistics or retrain.

| Family | ID | Normal / abnormal | ROC AUC | Standardized pAUC at 0.1 |
|---|---|---:|---:|---:|
| fan | 00 | 60 / 100 | .6300 | .4930 |
| fan | 02 | 60 / 100 | .8615 | .6763 |
| fan | 06 | 300 / 100 | .3373 | .5286 |
| pump | 00 | 60 / 100 | .7208 | .6298 |
| pump | 02 | 60 / 100 | .6122 | .6614 |
| pump | 06 | 300 / 100 | .3582 | .4789 |

Both previously inspected id_06 units score below chance. Replaying the same
1,440 recordings supplies no new confirmatory evidence.
