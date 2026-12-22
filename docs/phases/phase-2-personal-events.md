# Personalized event sensitivity on inspected id_04

Run from the repository root after screen training.

```powershell
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
.venv\Scripts\python.exe tools/research/personal_events.py
```

Using the same screening checkpoints and generated clips as listen.py,
compare source validation calibration, a replacement threshold using the
first ten healthy draw-0 enrollment clips, and replacement of both per-bin
residual statistics and threshold with these same ten clips. Thresholds
are the empirical 95th percentile of clip peak z. Enrollment and test paths
are disjoint. For each family three clean clips each yield eight synthetic
positives plus a clean and a nuisance control. There are 24 true events per
row. Negative-control counts are included in FP and span one minute.
Median temporal IoU includes zeros for missed overlaps.

| Family | Model | Calibration | Threshold | TP | FP | Control FP | F1 | Median IoU |
|---|---|---|---:|---:|---:|---:|---:|---:|
| fan | V2 | source | 22.38 | 5 | 8 | 0 | 0.270 | 0.000 |
| fan | V2 | threshold | 23.53 | 5 | 8 | 0 | 0.270 | 0.000 |
| fan | V2 | both | 21.39 | 6 | 88 | 18 | 0.102 | 0.000 |
| fan | V3.1 | source | 26.95 | 4 | 8 | 0 | 0.222 | 0.000 |
| fan | V3.1 | threshold | 28.18 | 4 | 8 | 0 | 0.222 | 0.000 |
| fan | V3.1 | both | 22.51 | 6 | 10 | 0 | 0.300 | 0.040 |
| pump | V2 | source | 21.49 | 0 | 301 | 60 | 0.000 | 0.000 |
| pump | V2 | threshold | 31.03 | 0 | 65 | 14 | 0.000 | 0.000 |
| pump | V2 | both | 21.20 | 2 | 13 | 0 | 0.103 | 0.000 |
| pump | V3.1 | source | 28.80 | 0 | 159 | 28 | 0.000 | 0.071 |
| pump | V3.1 | threshold | 31.67 | 0 | 23 | 2 | 0.000 | 0.000 |
| pump | V3.1 | both | 23.29 | 3 | 8 | 0 | 0.171 | 0.000 |

Full recalibration helped both pump models and sharply increased V2 fan
false alarms. Threshold adjustment alone left all pump events unmatched.
All results fall short of F1 .70 and median IoU .50. Estimates from ten
peaks are unstable and the same enrollment clips also determined the
personalized z scale. Repeat with separate scale and threshold clips across
several draws. Variants of a shared source are dependent. A single draw
and three source clips per family cannot establish real event sensitivity.
