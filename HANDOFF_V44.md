# PulseCheck V4.4 Recovery

## Product objective

Help users hear, locate and compare acoustic changes. Do not diagnose condition or safety. Keep machine classification offline.

## Git and recovery

Started feature/pulsecheck-v4.3 at b2728f8c3654f547a133ffe1516fa6aa16864167. Local recovery/v4.3-b2728f8 points to the starting commit only. Branch feature/pulsecheck-v4.4. App e5293ef, event work 7ae58d2, study ac0635b. The delivery commit contains this handoff. Use git log -1 and git status --short for the current commit and working tree.

Preserve pre-existing uncommitted local AI, configuration, README, action-log, verification and V4.2 changes. Do not reset or clean this working tree. To inspect the baseline separately use git worktree add --detach ../pulsecheck-baseline b2728f8. Do not force-push or merge into main. Check git ls-remote origin refs/heads/feature/pulsecheck-v4.4 before assuming remote delivery.

## Environment and hardware

Windows, Python 3.11.15, Torch 2.11.0+cu128. CUDA available. Two Torch CPU threads used. Target Ryzen 5 3600, 16 GB, GTX 1660 Super 6 GB per brief. No GPU benchmark. Ollama listed pulsecheck-ai, qwen3.5:4b and qwen3:4b. The existing local adapter worked. See docs/v44/qwen-contributions.md for a timeout, successful retry and rejected code.

## Completed work and evidence

See docs/phases/v44-report.md and experiments/v44/progress.json. Stereo silent-left input fixed. Timeline zoom, reference waveform and context controls added. Signed component challenges, bursts, 13 recording-level fits per fold, probability calibration and enrollment controls completed. The DSP control remains active. Separate signed evidence and operating thresholds. Attention is not a location guarantee.

No new research candidate passed. Top-three MIL AUC .6448. Medoid distance recall .5323 at .0738 FPR. Synthetic burst union F1 .6148, control highlight rate .70. Review docs/v44/rejected-approaches.md. The same six machines were inspected before. Repeated banks cannot establish generalization to new machines.

## Data, checkpoints and tests

Original local recordings are addressed through the existing .cache/v41 path arrays and experiments/v43/manifest.json. Keep .cache/v43/plots.npz for historical curves. .cache/v44 stores derived features, scores and attention only. Checkpoints were restored in memory. No weights committed. No active training.

Phase 1 stays open. Do not inspect sealed DCASE or reserved MIMII DUE. Do not start Phase 2. Gates require a fresh approved held-out unit. Session provenance is incomplete.

uv run python scripts/tasks.py check passed 333 Python tests, one optional ONNX skip, one frontend test, lint and type checks in the working environment. See docs/v44/validation.md. No remote CI or hardware validation claimed.

## Remaining blockers and next commands

Known limitations include weak transients, nuisance alerts, ambiguous crossings, recording variability and incomplete storage audit. Browser fixture used stubbed decoding. Independent event annotations, real device playback, HTTPS and host validation remain outstanding. Before launching, remind the user that this VM is loud. Record on a client near the machine. Noise can invalidate comparisons.

Read docs/v44/bug-registry.md, annotation.md and reproduction.md in docs/v44. Run git status --short then uv run python scripts/tasks.py check. Follow the existing phase and plan requirements before further changes.

## Exact continuation prompt

Continue PulseCheck from HANDOFF_V44.md on feature/pulsecheck-v4.4. Verify Git status, preserve existing edits, review docs/phases/v44-report.md and experiments/v44/progress.json, then plan independent event annotation and nuisance validation using eligible development data. Preserve Phase 1 and sealed confirmation data. Do not promote experimental model outputs.
