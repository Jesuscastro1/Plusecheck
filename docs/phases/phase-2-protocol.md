# Reproducing the exploratory screen

Use the README workspace install, the existing MIMII 6 dB subset under
ml/data/raw/mimii and attempt4-folds.csv (hash in metrics.csv). See the
[plan](phase-2-plan.md), [integrity check](phase-1-integrity.md) and
[frozen V2 paths and hashes](phase-1-checkpoints.md). Historical playback
requires those original runs including results.json and splits-phase1.csv.
No DCASE audio is required. Use a clean output directory for independent
reruns. Training resumes by skipping complete matching runs. Configuration
drift causes a refusal. Derived reports and dashboard assets are regenerated
in place. Preserve earlier exports separately when changing the protocol.

PowerShell from the repository root with the activated project environment,
PyTorch CUDA verified and one GPU worker. For CPU only, omit --device cuda
and replace repeats.py with individual screen.py V2 V3.1 calls using
--target id_00, id_02 and id_04 separately and --seed 42, 1337 and 2026.
CPU and GPU floating point results can differ. The recorded environment
used torch 2.11.0+cu128, deterministic operations and 20% GPU memory cap.

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
python tools/research/screen.py --device cuda
python tools/research/repeats.py
python tools/research/features.py
python tools/research/listen.py
python tools/research/report.py
python tools/research/event_matrix.py
python tools/research/scoring.py
python tools/research/enrollment.py
python tools/research/personal_events.py
python tools/research/robust.py
python tools/research/benchmark.py V2
python tools/research/benchmark.py V3.1
python tools/research/quantize.py
uv run python scripts/tasks.py check
~~~

Registry rows contain matched parent, feature overrides and SpatialAE
constructor overrides. The default is 128 Mel bins with the rest of
FeatureConfig unchanged. Each run records HEAD as the parent revision,
plus hashes of the actual model and runner in the local run.json.
The training screen uses normal source data and validation checkpoint
selection before testing. The local best.pt holds weights, mean and sd.
Use the same configuration for inference. Per-recording scores.csv stays
local. report.py regenerates comparison.csv and event_matrix.py adds timing
and localization. Timings in that matrix cover the model only on zero
tensors of the matching recording shape, two warmups then ten trials per
type on one CPU thread. See the separate real-clip deployment benchmark.

**The target host is a loud VM.** Make recordings on the client near the
asset. Background noise can invalidate comparisons. Host capability and
HTTPS require validation. Open ml/artifacts/screen/listening/index.html
locally after listen.py. No server or upload is needed. Start with fan-tone,
switch between original and enhanced tracks at a common playhead, compare
strengths .3, .65 and .9, and use blind mode to hide model identity.
All full tracks in each example share RMS and peak headroom. Raw source
WAVs stay unchanged. Gold boxes are estimates and dashed boxes are injected
truth. Unannotated real examples support inspection only. Image ranges are
-23 to 4 natural log power and 0 to 12 positive residual z. Time profiles
show the frame maximum. Browser render was checked, listening was not.

## Output contract

[Serialization schema](../../experiments/phase-2/output.schema.json)
comes from pulsecheck_ml.evaluation.output.Analysis. Supply measured
recording quality and baseline availability. Use raw DSP quality checks
plus independent background and operating-condition checks. Unknown,
inconsistent, noisy, clipped or quiet inputs and insufficient baselines
must withhold scores and regions. A single microphone cannot separate
steady interference from machine sound reliably. Keep decision_validated
false for all experimental models. The resulting inconclusive state can
carry research regions and a relative score. Only a validated decision
policy can report zero, one or multiple significant deviations. Report
seconds from clip start, Hz bounds, positive z peak and optional local
track references. The schema is a research boundary, separate from the
dashboard data format. Never present scores as failure probabilities.
Recommend repeating a recording under comparable conditions and consulting
manufacturer guidance. No component diagnosis or safety determination is
supported.

## Follow-up controls

Use the same environment with the screen results intact. Run the CPU
studies sequentially. The GPU study is independent and uses the complete
source fold described in [its protocol](phase-2-full-plan.md).

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python tools/research/personal_folds.py
python tools/research/matched_banks.py
python tools/research/normalization.py
python tools/research/operating.py
python tools/research/crossed.py
python tools/research/sustained.py
python tools/research/receptive.py
python tools/research/int8_probe.py
python tools/research/int8.py --mode native
python tools/research/int8.py --mode polyphase
python tools/research/full_source.py --device cuda
python tools/research/listen.py --full
python tools/research/full_report.py
node tools/research-dashboard/test.mjs
~~~

For CPU training omit --device cuda. The full-source folder is separate
from the short screen. A profile mismatch requires a fresh output location.
Complete both listening runs before full_report.py. The second listening
dashboard lives at ml/artifacts/full-source/listening/index.html. Blind
mode shuffles only enhanced sources. Listen to the original and one
enhancement, rate clarity and artifacts separately, then download the JSON
before closing the tab. Repeating a rating within the same trial, source,
strength and interval replaces that rating. The file identifies the model.
A browser session is not a controlled human study. Use independent listeners,
randomized trials, unchanged control tracks and held-out clips for one.
Local playback state tests use a simulated audio element. The later
[browser experiment](phase-2-export.md) also verified muted playback and
track switching on the VM. Listener preferences remain unmeasured.
