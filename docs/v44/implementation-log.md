# V4.4 implementation log

git status, rev-parse and branch verified. Initial ref writes denied, approved retry created recovery and feature branches. PowerShell wildcard searches corrected by searching directories. Local Python adapter probe responded. No baseline files staged.

## 2027-01-01 development sequence

- Baseline b2728f8 matches reviewed V4.3. Ollama list and python -m tools.local_ai verified installed models. The task queue documents the timeout and review.
- python -m experiments.v44.features verified all 1645 sources. The first pass extracted linear bands, the expanded replay added Mel controls. CPU study, banks and events modules produced the numerical artifacts. The report module caught float32 AUC drift. Integer-label recomputation and independent pair counting resolved the discrepancy. Reran the report with all 13 models and bounded curves.
- python -m experiments.v44.probes validated the attention replay and measured latency, serialization size and reconstruction. Local Chrome fixture initially captured the page before decoding. Stubbed rendering passed. node --check frontend/v4/app.js passed.
- Standalone pnpm absent on PATH. Project runner found bundled tools. Initial sandbox uv cache access denied. Approved uv run python scripts/tasks.py check passed. A queued Git sequence hit a mixed line ending formatting failure in report.py on three hooks after the plot-sampling edit. No failed hook created a commit. After user approval ruff format corrected the file and the full checks passed again. Local evidence directories docs/verification/20270101T181433929665Z and 20270101T181733110107Z contain the two reruns. No historical edits staged.
- Commits e5293ef for stereo and UI, 7ae58d2 for event experiments and recovery, ac0635b for MIL and calibration. Final documentation commit identified by git log -1 -- HANDOFF_V44.md. Verify publication with git ls-remote origin refs/heads/feature/pulsecheck-v4.4.
