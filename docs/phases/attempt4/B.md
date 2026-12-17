# Attempt 4 — Method B: handcrafted spectra + kNN

## Pre-registered parameters (written before any scoring)
Audio: `pulsecheck_dsp.io.load_wav`, channel 0, 16 kHz, 10 s clips. Folds file SHA-256
verified as `38b6fcb8…8060b1` before starting. id_06 is never read.

- `welch`: `scipy.signal.welch`, nperseg 2048, Hann, noverlap 1024, density scaling.
  128 log-spaced bands with edges `geomspace(50, 8000, 129)`; band value = log10 of the
  mean PSD over bins in [lo, hi) (if a band has no bin, the bin nearest its geometric
  centre), + 1e-20 floor.
- `env`: 4 sub-bands, Butterworth order 4 (SOS, zero-phase `sosfiltfilt`):
  50–500, 500–1500, 1500–4000 Hz band-pass and > 4000 Hz high-pass. Hilbert envelope,
  then `decimate` by 40 (400 Hz rate; FIR, zero-phase), mean removed, Welch nperseg 400
  (1 Hz bins), Hann, 50% overlap. Keep 1–200 Hz, pooled into 40 linear 5 Hz bands
  (log10 of mean power, 1e-20 floor). 4 × 40 = 160 dims.
- `welch+env`: concatenation (288 dims).
- Level variants: `raw`; `lvlnorm` = subtract the clip's mean log value of each feature
  block (welch block and env block separately), removing overall gain.
- Standardization: z-score with the bank's per-dimension mean/std (std floor 1e-8),
  fitted on the bank only; the test clips are transformed with it.
- Score: mean Euclidean distance to the k nearest bank rows (k = 1 is the nearest
  distance), k ∈ {1, 5}.
- Modes: `zero_shot` bank = fold `reference_train` ∪ `reference_validation`;
  `enroll_k{K}_d{d}` bank = `enroll` rows with draw = d and rank < K, K ∈ {5, 10, 50},
  d ∈ 0…4; variant suffix `+ref` = reference ∪ enrollment.
- Variant names: `{feature}_{level}_knn{k}` and `{feature}_{level}_knn{k}+ref`
  (the `+ref` variants appear only in enrollment modes). 12 zero-shot variants.

No parameters are tuned on target_test results; the grid above is the full set reported.

<!-- results and commands appended below after scoring -->

## Commands (run 2026-12-17, worktree branch `worktree-agent-a2da79dd93012bc77`)
```
export UV_CACHE_DIR=<repo>/.cache/uv
uv sync --all-packages --extra cpu
sha256sum ml/data/manifests/attempt4-folds.csv   # 38b6fcb8...8060b1, matches
# Rerun (regenerates B-scores.csv from a clean checkout, given audio; ~7 min CPU, cache rebuilt):
uv run python -m pulsecheck_ml.research.spectral_knn ml/data/manifests/attempt4-folds.csv --audio-root <repo>/ml/data/raw/mimii --cache ml/data/interim/attempt4_B_feats.npz --output docs/phases/attempt4/B-scores.csv
uv run python -m pulsecheck_ml.evaluation.attempt4 score ml/data/manifests/attempt4-folds.csv docs/phases/attempt4/B-scores.csv --output docs/phases/attempt4/B-metrics.json   # ~45 min (1000-sample bootstrap x 2232 rows)
# Report-only audit (RMS, Spearman, per-band |z|):
uv run python -m pulsecheck_ml.research.spectral_audit ml/data/manifests/attempt4-folds.csv docs/phases/attempt4/B-scores.csv --audio-root <repo>/ml/data/raw/mimii --output docs/phases/attempt4/B-audit.json
```
Feature extraction read 3,840 unique clips (reference, enroll, target_test; no id_06).

## Integrity checks
- Labels come only from the folds file (`label` column); the scorer joins on `path`.
- Score direction: kNN distance, higher = more anomalous, as pre-registered. No sign flips.
- The scorer accepted all 2,232 (variant, type, target, mode) groups: every one covers
  exactly the fold's target_test set, 108 normal / 100 abnormal per fold.

## Failures and fixes
- Worktree was created at 7996bd1 instead of base b8c2c17; fast-forwarded (`git merge --ff-only b8c2c17`) before starting.
- mypy: scipy has no stubs; added `scipy`, `scipy.*` to the existing `ignore_missing_imports` override in `pyproject.toml`. Fixed a no-any-return and a variable-shadowing typing error.
- Scoring takes ~45 min because of the bootstrap; not a failure.

## Deviations
None from the pre-registered grid. `B-scores.csv` is ~44 MB (464k rows), large for git.

## Results (zero-shot, from B-metrics.json)
Fan: best mean `welch_lvlnorm_knn5` 0.752 (folds 0.775/0.502/0.980), min fold 0.502.
Only `env_raw_knn1`/`knn5` (and `welch+env_lvlnorm_knn1/5`) are > 0.5 on all three fan folds:
`env_raw_knn1` 0.594 [0.512, 0.669] / 0.624 [0.552, 0.698] / 0.761 [0.685, 0.835].
Pump: every variant fails on id_04 (AUC 0.018–0.103). With 5 enrollment clips,
pump id_04 `welch_raw_knn5` is 0.93–1.00 across draws.
Audit (B-audit.json): on pump id_04 the target normals sit further from the reference
bank than the abnormals (mean |z| 1.96 vs 1.66 raw), driven by the 2.16–2.25 kHz bands
(|z| difference about -4.5), so the reference set does not match id_04's healthy state.
- `scripts/tasks.py check` passes (ruff, format, mypy, pytest 45 passed/1 CUDA skip, pnpm lint/typecheck/test) with the main checkout's `.tools/node/node_modules/.bin` on PATH and `pnpm install --frozen-lockfile --offline` in the worktree. Evidence: `docs/verification/20261217T203510530010Z`.
