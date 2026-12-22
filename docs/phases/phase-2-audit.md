# Recording metrics and latent structure on inspected units

## Scope and decision rules

The [per-run table](../../experiments/phase-2/audit-detection.csv) uses saved
mean patch MSE, including overlapping and edge-padded patches. Only whole
recordings enter evaluation. Each model sees the same 108 normal and 100
abnormal test clips within its machine type and target ID. The audit checks
paths and labels against the frozen folds, verifies separation from training
and validation, and checks ROC-AUC against the stored result.

- AP is non-interpolated average precision, summing precision weighted by
  increments in recall. Test prevalence is 100/208 and will generally
  differ from the household setting.
- The ROC columns report maximum observed recall at FPR no greater than
  1%, 5% and 10%, without interpolation. These are retrospective summaries.
  The standardized partial AUC integrates through 10% FPR.
- For an actual operating rule, flag scores strictly above the source
  validation 95th percentile using the higher order statistic. This picks
  the maximum for the screen's 16 validation clips and the 206th sorted
  score for 216 full-source validation clips. The same validation data
  informed checkpoint selection. The observed FPR and FNR assess transfer
  to the held-out target. No 5% calibration guarantee applies.
- Per-class mean and sample SD describe reconstruction scores. Spearman
  rho compares score to RMS after DC removal, for all clips together and
  separately by class. RMS is a level proxy. Correlation cannot establish
  gain causality. See the [paired stress tests](phase-2-robust.md).
- Deltas compare with V2 for V3.1 and otherwise use the registry parent
  when available within the same budget, machine, target and seed. V2 is its
  own reference. Percentile 95% intervals use 2,000 class-stratified paired
  bootstrap samples on sorted paths for AUC and AUC differences. These
  condition on the model and sampled machine. They assume independent clips
  within classes and do not correct for multiple comparisons.
- The [seed table](../../experiments/phase-2/audit-seeds.csv) first computes
  each seed's equal-unit macro AUC and minimum unit AUC. It then reports
  means and sample SD across seeds. Blank SD means only one training seed.
  Only V2 and V3.1 screens cover all six development units. Compare the
  other variants on id_04 alone.

## Main results

The source validation cutoff transfers poorly. In 66 of 68 runs, more
than 10% of the target normals triggered alerts. These runs overlap and
are not independent replications. Below are the paired seed 42 id_04
results, including the gap between retrospective ROC performance and
actual source-threshold operation.

| Fit | Unit | Encoder | AUC | AP | Recall at <=10% FPR | FPR | FNR | RMS rho |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Screen | Fan | V2 | .902 | .886 | .53 | .370 | .06 | .720 |
| Screen | Fan | V3.1 | .866 | .864 | .53 | .815 | .00 | .686 |
| Screen | Pump | V2 | .259 | .353 | .02 | .648 | .71 | .389 |
| Screen | Pump | V3.1 | .213 | .343 | .02 | .843 | .65 | .700 |
| Full | Fan | V2 | .632 | .658 | .19 | .981 | .00 | .430 |
| Full | Fan | V3.1 | .537 | .544 | .17 | 1.000 | .06 | .325 |
| Full | Pump | V2 | .393 | .396 | .01 | .352 | .83 | .220 |
| Full | Pump | V3.1 | .430 | .418 | .02 | .602 | .49 | .216 |

Across the six-unit screen, macro AUC was .642 (seed SD .018) for V2 and
.598 (.041) for V3.1. Mean worst-unit AUC was .281 (.064) and .195 (.022),
respectively. Full-source fan V3.1 flagged every normal recording.
Neither cutoff is ready for household alerts.

## Latent-space probe

Use one fixed seed 42 id_04 screen encoder per type and architecture.
For each of IDs 00, 02 and 04 take the first 32 recordings per class
ordered by SHA-256 of the test path. All clips are outside model fitting.
IDs 00 and 02 supplied other recordings for training. This analysis has
192 independent file paths per type, with matched synthetic copies.
Average the post-ReLU latent grid over patches and time, retaining
channel and frequency, then compute Euclidean silhouette by known labels.
Higher values indicate greater separation relative to within-group scatter.

| Encoder | Identity, normals | Identity, both classes | Abnormality, clean | Added noise |
| --- | ---: | ---: | ---: | ---: |
| Fan V2 | .486 | .335 | .026 | .206 |
| Fan V3.1 | .425 | .276 | .030 | .119 |
| Pump V2 | .317 | .159 | .154 | .036 |
| Pump V3.1 | .289 | .176 | .087 | .031 |

The noise comparison uses original versus paired 10 dB SNR white-noise
copies. It does not identify real background sources. Identity separates
more strongly than abnormality for fans. Pump V2 gives similar values for
both labels on balanced clean clips. Within pump 04, abnormality separation
reaches .308 for V2 even when zero-shot error ranks anomalies below normals.
Separation has no direction. A well-delimited group need not be farther from
the training manifold. The [full probe](../../experiments/phase-2/audit-latent.csv)
also reports within-unit results. A binary recording label does not identify
a specific fault. Operating mode and real noise labels are unavailable here.

## Enrollment

![Reference counts and draw ranges](../../experiments/phase-2/audit-enrollment.png)

The source point uses 64 other-unit references. Positive counts replace
these with target normals. Neighbors average the closest three Euclidean
distances or all available when fewer than three. Fusion averages latent
distance and reconstruction error standardized against validation data.
The shading spans five draws on the same tests. The source-to-personal
transition changes bank composition and size. See the
[three-fold comparison](phase-2-personal-folds.md) and
[actual alert rates](phase-2-operating.md) before choosing a bank size.

## Reproduction

After generating the screen runs, full-source checkpoints and enrollment.csv,
run from the repository root in PowerShell. All three scripts use CPU.

~~~powershell
$env:OPENBLAS_NUM_THREADS=1
$env:OMP_NUM_THREADS=1
.venv/Scripts/python.exe tools/research/audit_detection.py
.venv/Scripts/python.exe tools/research/audit_latent.py
.venv/Scripts/python.exe tools/research/audit_curves.py
~~~

