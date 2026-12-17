# Phase 1 — Attempt 4 protocol (pre-registered before any Attempt 4 scoring)

Requested by the user on 2026-12-17. Gate option (c) stands: the Phase 2 gate is
**zero-shot** AUC clearly above 0.5 on a held-out unit, per machine type. Enrollment
results are reported, but they do not count toward the gate.

## Units
| Role | Units | Use |
| --- | --- | --- |
| Dev | id_00, id_02, id_04 (fan, pump) | All method and hyperparameter selection, via leave-one-unit-out (LOUO) folds |
| Exploratory | id_06 | Already inspected in Phase 1. The lead scores only the selected method(s) on it. Never used for selection |
| Confirmatory | **none available in MIMII** | MIMII 6 dB has only ids 00/02/04/06. Candidate: DCASE 2020 Task 2 evaluation units id_01/03/05 (MIMII-derived; separate download, licence check and **user approval needed**) |

## Correction to the architecture review
A per-unit z-score (μ/σ from healthy enrollment clips) is a monotone transform within a
unit, so it **cannot change a single unit's AUC**. id_06's AUC of 0.34 is an inversion
*inside* id_06. Enrollment can help only where it changes the reference set (kNN memory
banks) or the model itself (fine-tuning). The review's F1 test is replaced accordingly.

## Folds (frozen)
`ml/data/manifests/attempt4-folds.csv`, built by
`uv run python -m pulsecheck_ml.evaluation.attempt4 folds ml/data/manifests/splits.csv --output ml/data/manifests/attempt4-folds.csv`.
For each type × target unit T in the dev set:
- `reference_train` / `reference_validation`: train/validation normals of the *other two* dev units.
- `target_test`: T's `test_seen` clips (normal + abnormal). These are the only clips scored.
- `enroll`: for draws d = 0…4, a seeded sample of 50 clips from T's **train** split; the
  K-subset for K ∈ {5, 10, 50} is rank < K (nested). Enrollment never touches T's tests.

No method may read T's train/validation clips in zero-shot mode, or any `test_*` clip
for fitting, normalization, thresholds, early stopping or hyperparameters.

## Methods (one agent each, separate git worktrees)
- **A. Frozen BEATs + kNN.** Pretrained BEATs encoder, no fine-tuning. Clip embedding = mean-pooled final layer. Cosine kNN distance to the memory bank, k ∈ {1, 5}. Zero-shot bank = reference normals; enrollment bank = the K enrollment clips (variant `+ref`: reference ∪ enrollment).
- **B. Handcrafted spectra + kNN.** Welch log-PSD and Hilbert-envelope modulation spectra, with and without per-clip level normalization, standardized on the bank, then kNN (k ∈ {1, 5}).
- **C. AE control + audit.** The Attempt 3 architecture (32, 64, 8) and `ae3_scratch_gpu.yaml` hyperparameters, trained from scratch per LOUO fold on `reference_train` with early stopping on `reference_validation`. Scores: patch-mean MSE (control), top-3 patch MSE, and band-limited (< 4 kHz) MSE. Audit: Spearman correlation of score vs clip RMS, and per-band error for normal vs abnormal, per target unit.

## Output contract (every agent)
A CSV with columns `variant,machine_type,target,mode,path,score` (higher = more
anomalous). `mode` is `zero_shot` or `enroll_k{K}_d{d}`. Every variant must cover every
`target_test` clip of every fold it reports. Metrics come **only** from
`uv run python -m pulsecheck_ml.evaluation.attempt4 score <folds> <scores> --output <json>`:
ROC-AUC with a stratified bootstrap 95% CI, McClish pAUC (FPR ≤ 0.1), and
TPR at FPR = 0.1. Plus one rerun command that regenerates the CSV from a clean checkout.

## Selection rule (fixed now)
Per machine type, the candidate is the zero-shot variant with the highest mean LOUO
ROC-AUC. Ties within 0.01 go to the simpler method (B < C < A). The AE control
(C, patch-mean) is the baseline every method is compared with. A candidate is carried
forward only if every LOUO fold's AUC is > 0.5.
The lead then scores only the candidates on id_06 (exploratory) and, if approved, on the
confirmatory units.
