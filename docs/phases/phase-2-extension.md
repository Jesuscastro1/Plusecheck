# Development replication and deployment follow-up

The main [research report](phase-2-final-report.md) covers the screen
and the original four full-source runs. This extension fills evidence gaps
without changing the Phase 1 gate. The input brief was created at 21:10:58
UTC on December 19. The full-source report was created at 21:37:19 UTC,
26 minutes 21 seconds later. The 64 small fits recorded 52.49 seconds of
training loops in aggregate, and the four long fits recorded 575.84 seconds.
Those times exclude preprocessing, evaluation, writing and research. They
fall within the earlier interval and should not be added to it. File times
approximate the work interval and cannot establish uninterrupted labor.

## Results ready to review

| Question | Evidence |
|---|---|
| Does a source threshold transfer? | [Detection and latent-space audit](phase-2-audit.md). A 95th percentile rule exceeded 10% FPR in 66/68 runs. |
| Can healthy-only adaptation rescue the pump? | [Decoder tuning](phase-2-decoder-fit.md). None of 100 fits resolved inversion. |
| Do highlights indicate the labeled event? | [28 model/example pairs](phase-2-examples.md). Both models missed the two selected controlled tones. |
| Which listening transform helps? | [360 comparisons](phase-2-playback.md). Personalized power subtraction modestly improved energy ratios with greater spill. No listening winner. |
| Does INT8 preserve event behavior? | [Event drift](../../experiments/phase-2/int8-events.csv). See below. |
| What works outside PyTorch? | [ONNX and Chrome](phase-2-export.md). All graphs passed. FP16 graph AUC fell by at most .000741 on CPU. |
| Can DSP use less memory? | [Streaming probe](phase-2-streaming.md). A replayable 60-second 128-bin input used 2.23 MiB instead of 47.63 MiB of traced allocations. |
| Where is the human evidence? | [Blinded protocol](phase-2-human-study.md). Review materials exist. No independent labels or judgments have been collected. |

## Precision and event decisions

Run python tools/research/precision_events.py with one BLAS thread after
the screen and listen.py. All FP32 event counts reproduced. Use the
polyphase path from [deployment](phase-2-deployment.md), fit activation
ranges on training normals and carry over FP32 residual statistics and
thresholds. For the refit rows only, recompute the residual scale and
threshold from quantized source validation maps. Tests remain unchanged.

| Model | Precision | TP | FP | FN | F1 | Control alarms/min |
|---|---|---:|---:|---:|---:|---:|
| V2 | FP32 | 5 | 309 | 43 | .028 | 30 |
| V2 | INT8 | 5 | 365 | 43 | .024 | 36 |
| V2 | INT8 refit | 5 | 345 | 43 | .025 | 34 |
| V3.1 | FP32 | 4 | 167 | 44 | .037 | 14 |
| V3.1 | INT8 | 6 | 205 | 42 | .046 | 18 |
| V3.1 | INT8 refit | 5 | 208 | 43 | .038 | 18 |

All medians of temporal IoU were zero. Small recording AUC changes did
not imply stable event decisions. Treat all event displays as exploratory.

## Full matrix

The [registered design](phase-2-matrix-plan.md) has 16 configurations,
three development folds, three seeds and two machine types. Four compatible
full-source results count toward the 288 cells. The screen does not count.
See ml/artifacts/matrix/status.json for the latest finished count and
active fit. Its updated field is Unix time at job transition. history.json
inside the active run records validation losses. Check train-staged.log, errors-staged.log
and the worker process before assuming the queue is live. A static status
file cannot establish that training is running.

From the project root, these are the reproduction commands. Do not start
a second worker while the first is active.

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
.venv/Scripts/python.exe tools/research/queue_matrix.py --device cuda --memory-fraction 0.50
~~~

A local socket bound without listening prevents concurrent workers. A
PAUSE file under ml/artifacts/matrix requests a stop after an epoch.
Move that marker aside before resuming. Checkpoints include Adam state,
CPU shuffle RNG state, weights, elapsed training time and validation history.
The model uses no dropout. A completed result is published after scoring.
Keep the original source recordings and feature settings unchanged when
reusing the local cache. Use a new folder for experiments on changed data.

Local metrics.csv is refreshed at job boundaries. Running matrix_report.py
on its own produces a provisional recording-metrics.csv. The queue calls
it at exit. Only complete sets of 18 fits enter a per-model matched
summary. Once all 288 cells exist, matrix-recordings.csv and
matrix-summary.csv are written under experiments/phase-2. Deltas use
the registry parent, the same recordings and matched seeds. AUC intervals
use 2,000 class-stratified bootstrap draws with the same recording indices
across models and seeds for each unit. Unit samples are drawn separately.
The seed SD describes variation of the six-unit mean. These intervals
cannot quantify population uncertainty across new appliances.

No qualifying finalist has been established. Additional training on
inspected units does not grant access to the sealed confirmation set.

## Additional localization control

The [fixed design](phase-2-shape-plan.md) tested a narrow spectral peak
and a broad spectral change in parallel. Each one uses per-frequency
log power relative to the healthy median with 512-sample periodic Hann
windows and a 128-sample hop. A peak activates an interval at the
healthy calibration threshold. The interval continues to half that level.
For narrow changes, report the 5th through 95th percentile frequency
of the strongest relative bin with a one-bin margin. For broad changes,
report the full band. No test score changes calibration parameters.

Run python tools/research/shape.py after the crossed experiment. The
[first 464 examples](../../experiments/phase-2/shape.csv) use identical
paths and generation seeds to crossed.csv. The other 928 use the same
design on development units 00 and 02. All are exploratory. Labels are
known for the additive signal, not for preexisting mechanical conditions.

| Group | True positives | False positives | Missed | F1 |
|---|---:|---:|---:|---:|
| Matched id_04 | 66 | 121 | 366 | .213 |
| Other development units | 86 | 31 | 778 | .175 |
| Overall | 152 | 152 | 1144 | .190 |

The overall median time and frequency overlaps were zero. Of the 152
matches, 151 were at 0 dB background-to-event RMS, one at 10 dB and none
at 20 dB. Ten false triggers occurred across the 16 minutes of controls.
Pump 02 produced no detections. The small change from .199 to .213 on
matched data does not justify promotion. These examples repeat backgrounds,
so 1,392 rows represent just 48 independent file paths. Do not infer
mechanical fault localization or a reliable minimum detectable level.

## GPU scheduling change after fit 70

At the user's request the worker now has a 50% PyTorch CUDA allocator
ceiling on this 6 GiB GPU. The initial 20% ceiling was a VRAM limit.
The same single worker now stages one epoch on-device with index_select,
using the same seeded CPU permutation and 64-patch batches. Validation
transfers one vector of partial sums, with the same Python summation order.
Use train.log and errors.log for the initial segment, and train-staged.log
and errors-staged.log after restart. The current run.json identifies the
previous configuration hash at the transition.

Run python tools/research/staging_check.py on CUDA separately from training
to reproduce the control. In four synthetic V2.2 epochs at full patch counts,
weights, BatchNorm buffers and validation losses matched exactly. The warm
median fell from 1.738 to 1.662 seconds and peak PyTorch tensor allocation
rose from 325 to 642 MiB. Steady live GPU samples were 91-92% before and
96-98% after. These short samples do not imply the same speedup for all
variants. No clock, voltage, fan or system power settings were changed.

When the full queue finishes, matrix_report.py also writes the Markdown
comparison to docs/phases/phase-2-matrix-results.md. The worker does not
automatically open the Phase 1 gate or consume fresh evaluation data.
