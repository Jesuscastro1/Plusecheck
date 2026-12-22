# Phase 2.1 spectral and score audit

All measurements concern development fan and pump units 00, 02 and 04.
Original V2.1 denotes the archived 128-bin V2 at 20 Hz throughout this report.
The corrected series uses separate identifiers and checkpoints.

## Fix 1 · Sparse filters confirmed, amplification mechanism rejected

At 16 kHz with a 1,024-point FFT, the spacing is 15.625 Hz. All filters
use HTK Mel spacing and Slaney area normalization. The two sparsely sampled
triangles at 128 bins have full widths 29.48 and 30.05 Hz. Their half widths
are narrower than one FFT interval. No filter was empty. None of the four
available matrix logs contained “Empty filters detected”. The shared DSP
would raise an error on an empty row.

| Mel bins | Low Hz | FFT | Minimum nonzero weights | Single-support rows, zero based |
|---:|---:|---:|---:|---|
| 64 | 20 | 1024 | 3 | None |
| 128 | 20 | 1024 | 1 | 2, 3 |
| 128 | 50 | 1024 | 1 | 2, 3 |
| 128 | 100 | 1024 | 2 | None |
| 128 | 20 | 2048 | 3 | None |

The minimum saved standard deviation across 54 full-budget V2, V2.1 and
V3.1 checkpoints was 0.6424 times its run median. No value crossed the
0.001 diagnostic threshold. A 0.1 floor changes no feature. The measured
mean squared errors on 128-bin rows 2 and 3 were .3845 normal and .3918
abnormal against .3942 and .4010 over all bins. Seed 42 replay reproduced
all 2,496 archived recording scores to 1e-4 relative tolerance including
the historical padded patch. These are six-unit averages. Whether changed
FFT or minimum frequency improves discrimination requires matched fits.
Retain the original results with the Fix 1 sparse-support caveat.

![Per-bin residuals](../../experiments/phase-2.1/spectral-residuals.png)

## Fix 2 · Inversion is unit dependent

**2a. Sign and labels passed.** The historical evaluator and attempt4 use
abnormal as 1. Screen and full-source paths map the same labels and use
positive squared error. SpatialAE squares its signed residual. Aggregation,
export and quantization paths use positive error or distance. Enrollment
fusion averages increasing standardized scores, which can be negative.
The archive audit checked 1,768 score series across 367,744 recording entries,
including valid-frame, quantized and enrolled predictions. All primary saved
mean AUCs replayed. These rows reuse clips. The archive count can grow.

The added-noise unit test isolates orientation with an exact clean template.
For 60 actual checkpoint probes on the first normal test clip per fold,
59 raised MSE with fixed Gaussian noise (sigma .1, seed 42). V2 pump 04
seed 2026 fell from .69845 to .65745. A trained model need not respond
monotonically to every noise source. No sign correction was applied.

**2b–d. Level is a plausible contributor on fan 02.** The table averages
full-budget scores and Spearman correlations over seeds 42, 1337 and 2026.
RMS refers to raw channel 0. Flatness is the frame mean geometric/arithmetic
power ratio over positive FFT bins above 20 Hz, with a 1e-12 floor.

| Unit | RMS AUC | V2 AUC | V2 inverse | V3.1 AUC | V3.1 inverse | V3.1 rho RMS | Flat normal / abnormal | V3.1 rho flat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fan 00 | .694 | .605 | .395 | .576 | .424 | .081 | .039 / .025 | −.371 |
| Fan 02 | .324 | .410 | .590 | .267 | .733 | .610 | .109 / .115 | .202 |
| Fan 04 | .964 | .716 | .284 | .531 | .469 | .317 | .069 / .051 | −.141 |
| Pump 00 | .674 | .609 | .391 | .448 | .552 | .378 | .176 / .144 | .363 |
| Pump 02 | .927 | .492 | .508 | .254 | .746 | −.060 | .113 / .162 | .155 |
| Pump 04 | .452 | .329 | .671 | .368 | .632 | .194 | .223 / .222 | −.449 |

Only fan and pump 02 had higher mean abnormal flatness. Both had positive
pooled score-flatness correlations for all three architectures, contradicting
the proposed low-error mechanism there. Within pump 02 the V3.1 correlation
was −.426 on normals and +.581 on abnormals. Pump 04 had a negative
association but nearly identical mean flatness. No single mechanism explains
all inversions. Reversing ranks simply complements AUC and harms other units.

**2e. BatchNorm shift partly supported.** The final validation pass sets eval
mode and loading state preserves it. All 60 replay models and submodules
were checked in eval mode. To diagnose shift on seed 42, reset only the
five BN buffers and recompute cumulative batch statistics on ten batches
of five healthy enrollment clips in draw-0 rank order. Score in eval mode
without any optimizer step, test clips or changes to saved parameters.
This changes target exposure and is diagnostic only.

| Unit | Frozen V3.1 | Recalibrated |
|---|---:|---:|
| Fan 00 | .581 | .618 |
| Fan 02 | .275 | .460 |
| Fan 04 | .537 | .525 |
| Pump 00 | .423 | .553 |
| Pump 02 | .204 | .349 |
| Pump 04 | .430 | .385 |

Mean AUC rose from .408 to .482. Four units improved, three still inverted.
Only the short id_04 screen offered matched GroupNorm and no-normalization
controls at audit time. Fan AUCs were .866 frozen, .578 recalibrated, .775
GroupNorm and .877 none. Pump scored .213, .277, .207 and .178 respectively.
The pump inversion persisted without BN.

![Score and normalization comparison](../../experiments/phase-2.1/spectral-inversion.png)

## Reproduction

From the repository root, with the archived development runs available, run

```powershell
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
.venv\Scripts\python.exe tools/research/spectral.py
.venv\Scripts\python.exe tools/research/inversion.py
.venv\Scripts\python.exe tools/research/score_paths.py
.venv\Scripts\pytest.exe -q ml/tests/test_spectral_diagnostics.py
```

Seven tests passed. Cache writes warned of denied access. Ruff flagged unused
imports and loop variables during development, corrected before the final check.
See experiments/phase-2.1/spectral-*.csv for bank support and weights, log
counts, per-bin deviations and residuals, score paths, probe pairs, raw
clip statistics, per-unit results and paired BN predictions.
