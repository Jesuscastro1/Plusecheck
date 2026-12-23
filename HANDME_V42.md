# PulseCheck V4.2 — HANDME

## 1. Current objective
Recover anomalous recordings with macro false alarms strictly below 5%, misses at most 20%, recall at least 80%, AUC .920 and worst unit .820. Five healthy references. Preserve lightweight listening tools.

## 2. Repository state
https://github.com/Jesuscastro1/Plusecheck · baseline ce2ce9f2dfacc7e2cd66f2852978e3cd433217d7 on main. Work on feature/pulsecheck-v4.2. Preserve the three .claude worktrees and existing excluded CSVs. See checkpoint journal below for changes.

## 3. Environment
Windows PowerShell, uv and Python 3.11. Keep UV_CACHE_DIR under .cache/uv. Development inputs ml/data/raw/mimii and ml/data/manifests/attempt4-folds.csv. Local feature caches .cache/v41 and .cache/v42.

## 4. Completed work
Inspected repository state. No V4.2 measurements yet at initialization.

## 5. Agent status
See experiments/v42/progress.json and docs/v42/handoffs. Shared branch, exclusive paths in coordinated waves.
1. Baseline and missed faults
2. Calibration
3. Variance and distances
4. Temporal detection
5. Gain and domain shifts
6. Operating states
7. DSP and fan 00
8. Self-supervised features
9. Few-shot learning
10. Lightweight distillation
11. Fault recovery ensemble
12. Independent audit

## 6. Experiment results
Historical V4 envelope .8867 AUC, V4.1 M12 .9046. Reproduce before comparing. No independent confirmation.

## 7. Research decisions
Retain existing customer behavior unless all gates and independent checks pass. No test-label fitting.

## 8. Failed experiments
Historical event fusion flagged 60/60 healthy clips. Do not promote.

## 9. Running processes
At initialization none. Verify live jobs with Get-Process and local output timestamps.

## 10. Remaining work
Baseline, audit, common evaluator, candidate studies, expanded comparisons, tests, branch and pull request.

## 11. Data restrictions
Seal DCASE and independent machines. Respect noncommercial dataset terms. Never commit recordings or weights. Measured clips and repeated draws are not separate machines.

## 12. Tests
Run uv run python scripts/tasks.py check and uv run python scripts/tasks.py build. Before launching the browser remind the user the VM is loud. Capture near the machine on a client device. Noise, host capability and HTTPS need validation.

## 13. Next model instructions
1. Read the latest checkpoint below.
2. Check git status and active workers.
3. Inspect progress.json and per-agent handoffs.
4. Verify inputs, restore caches and use only development folds.
5. Resume the first unmet milestone, preserve main and check CI.

## 14. Final completion criteria
Reproducible comparisons, measured decisions, passing tests, updated handoffs and verified branch. Release approval is separate.

## Checkpoint journal

22:15 Central, 2026-12-22. Remote main verified ce2ce9f. Recovery tag pulsecheck-v4.1-final pushed. Branch feature/pulsecheck-v4.2. Baseline 237 passed, one skipped plus one frontend pass. Windows 10, Python 3.11.15, 12 logical CPUs, GTX 1660 SUPER, 175.9 GB disk free. Agents 01, 03 and 12 active. Frozen manifest, five references, 208 queries per unit. common.py validated development labels. Isolated replay running via python -m tools.research.v42.replay, logs .cache/v42/replay/*.log. Check Get-Process python and log timestamps before restarting. V4.1 scores remain reference only. No selection yet.
