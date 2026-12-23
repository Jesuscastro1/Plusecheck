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

22:17. Initial checkpoint 0690ee7 pushed. Agent 01 replay verified M12 .90456 AUC / .05494 FPR / .47933 misses. Of 600 anomalous clips, 221 consistently missed across all banks. Agent 03 generated 20 distance methods for 5, 30, 100 draws with focused tests passing. Baseline cache assertions passed. See agent_01 and agent_03 handoffs. Agents 04, 06 and independent audit in progress. Isolated replay still active.

22:40, 2026-12-22 (Claude Code session; Codex session ended ~22:20, no python processes alive, replay logs complete at 22:19).
- Score caches present for agents 01 (forensics), 03 (distances), 04 (temporal), 06 (states) at 5/30/100 draws in .cache/v42. Agents 02, 05, 07-11 have NOT started; agent 12 wrote docs/v42/protocol.md only.
- NEW experiments/v42/compare.py: runs every cache through evaluate.py (other-unit healthy cutoff, 5% budget, paired whole-unit bootstrap vs M12). Output experiments/v42/comparison.json. Run: uv run python -m experiments.v42.compare [5 30 100]. No test yet; add ml/tests/test_v42_compare.py.
- Result: ZERO of 56 methods pass all five gates at any draw count. M12 reproduced exactly (.9046/.0549/.4793). Best miss rate is M1 == D_mad (identical arrays, dedupe) at .379 FNR, .0636 FPR, 5 draws. Misses sit at 38-51% everywhere vs <=20% target; worst-unit AUC mostly < .82 (fan 00).
- Interpretation: distance/state/temporal reformulations do not close the miss gap. Agent 01 shows 839/1438 M12 misses overlap the healthy ranking (rank problem, not threshold), 599 are threshold-transfer. Fan 00 FPR 19% blocks a lower cutoff.
NEXT (in order):
1. Add test for compare.py; run uv run python scripts/tasks.py check; commit compare.py + comparison.json + v42 scripts/tests (no caches) and push feature/pulsecheck-v4.2.
2. Start agent 02 (calibration: per-unit healthy-reference cutoffs, family-wise threshold, family=True path in evaluate.threshold) - targets the 599 threshold-transfer misses.
3. Agents 05 (gain/domain), 07 (DSP + fan 00), 08 (self-supervised/BEATs), 11 (ensemble of complementary banks: M3/M10/prefix recover 103/203/78 M12 misses).
4. Agent 12 independent audit of comparison.json before any promotion. Phase 1 gate in AGENTS.md (held-out unit AUC) still governs; do not claim Phase 2.

22:55, 2026-12-22. Agent 02 calibration done (experiments/v42/calibration.py, handoff agent_02.md). Leave-one-out self-scores of the 5 references normalize each draw; cutoff transferred from other units. AUC unchanged by construction. Best: C_M12_max FPR .0494 / misses .4497 (5 draws); C_M0_max misses .3657 at FPR .0515. No gate pass. Remaining gap is ranking, not threshold. NEXT: agent 11 ensemble of complementary banks (M3/M10/prefix) using C_*_max normalization, then 07 (fan 00), 05, 08.

23:10, 2026-12-22. Agent 11 ensembles done (experiments/v42/ensemble.py, handoff agent_11.md). Set C = C_M0_max + C_M12_max + BEATs diagonal, z-scored from other units' healthy queries. E_C_mean: AUC .9426, worst .7995, FPR .0556, misses .3597 (5 draws); 100 draws .9469/.8038/.0515/.3613. First candidate past macro AUC gate; still fails worst AUC, FPR, misses. BEATs component chosen after seeing dev AUC (not confirmation). Fan 00 is binding (AUC .80, misses 72-89%). NEXT: agent 07 DSP + fan 00, then 05 gain/domain, 08 self-supervised; re-run ensemble with any fan 00 improvement; agent 12 audit.

23:30, 2026-12-22. Agent 07 DSP done (experiments/v42/dsp.py, handoff agent_07.md). hires/tonal/mel/mod families from raw WAVs, all units. NEGATIVE: best fan 00 AUC .719 (mel) vs .800 for E_C_mean; pre-registered ensemble D (C + hires + mod) worse than C (.9311/.7629/.0556/.4053). Fan 00 looks capped ~.80 for hand-built spectra. E_C_mean remains best candidate; no gate pass. NEXT: agent 08 self-supervised (BEATs layers / other encoders, GPU check first), agent 05 gain/domain; then agent 12 audit. dsp_features.npz is local cache (26 s rebuild).
