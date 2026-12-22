# Healthy enrollment on inspected id_04 units

After completing the V2 and V3.1 seed 42 screening runs, use PowerShell from the root.

```powershell
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
.venv\Scripts\python.exe tools/research/enrollment.py
```

The runner replays CPU MSE against screen scores at 1e-4 relative tolerance.
All four passed. The hash-pinned attempt4 manifest defines five ordered draws
of normal enrollment recordings per family. Prefixes of each draw share the same
disjoint 108 normal and 100 abnormal evaluation clips across methods.
The 0 column uses all 64 source training normals as references.
All other columns use only target enrollment references.

## Mean recording ROC AUC for spectral nearest neighbors

| Mel bins | Family | 0 | 1 | 3 | 5 | 10 | 20 |
|---|---|---:|---:|---:|---:|---:|---:|
| 64 | fan | .672 | .878 | .924 | .932 | .950 | .968 |
| 64 | pump | .084 | .922 | .978 | .984 | .991 | .996 |
| 128 | fan | .679 | .866 | .918 | .928 | .948 | .967 |
| 128 | pump | .055 | .952 | .990 | .992 | .996 | .998 |

Score each time-averaged, source-standardized log Mel spectrum by mean distance
to its three closest healthy spectra (one if only one available).
This uses no neural inference. At 10 clips the FP32 bank takes 2,560 or 5,120
bytes plus source normalization. The corresponding AUC differences against
screen reconstruction MSE are +.048 [.011,.087], +.733 [.664,.798],
+.082 [.039,.131] and +.782 [.716,.845] in table order. Differences combine
a scoring change and enrollment. The 0 column isolates the reference change.

The latent version averages across patches and latent time, preserving
channels and frequency. At 10 clips its AUC was .929/.992 for V2 fan/pump
and .940/.942 for V3.1. Equal fusion after source-validation standardization
with reconstruction MSE fell to .588 and .439 on pumps. Fitting only the
decoder output bias by the exact least-squares update from enrollment
residuals reached .252 and .220 on pumps. Avoid both as defaults.
The source-only spectral diagonal score achieved .993 on each fan screen
but .270/.250 on pumps. This reversal suggests a strong reference mismatch.
The design cannot untangle identity, noise and load effects.

## Evidence and limitations

See experiments/phase-2/enrollment.csv for per-draw AUC, standardized pAUC
and raw FP32 bank bytes. Methods also include nearest Euclidean and cosine
distance, mean absolute deviation from the coordinate median, and diagonal
Mahalanobis distance with a ridge equal to 10% of average variance (floor
1e-7, at least five references). The paired companion CSV reports draw
ranges and 2,000 stratified paired recording bootstrap replicates of mean
AUC differences against MSE. Seed 42 is fixed. The 95% intervals condition
on the fitted models, clips being independent within class and five draws,
without multiplicity correction. Repeated draws share tests. Raw scores
are local in ml/artifacts/screen/enrollment_predictions.csv.

The results are promising but inconclusive. Test 10 healthy clips and
64 bins on independently sampled assets, preserving a five-clip control.
Time averaging loses event timing. These scores cannot validate personalized
localization. Test per-bin residual calibration on held-out injected events
before using references to highlight changes. No claim of real fault accuracy
or fresh-unit gate passage follows from this screen.
