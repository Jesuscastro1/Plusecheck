# Attempt 4 — Method A: frozen BEATs + cosine kNN

Agent A, 2026-12-17. Protocol: `docs/phases/phase-1-attempt4-protocol.md`. Folds file
SHA-256 verified `38b6fcb8…60b1` before starting. The scorer and folds were not modified.

## Method
- Encoder: BEATs iter3+ (AS2M) self-supervised checkpoint, frozen, `eval()`, no fine-tuning.
- Input: `pulsecheck_dsp.io.load_wav(path, channel=0)` (16 kHz, 10 s), BEATs' own
  preprocessing (×2^15, 128-bin Kaldi fbank 25/10 ms, `(x-15.41663)/(2*6.55582)`).
- Clip embedding: mean over time of the final-layer features (768-d), cached per path in
  `ml/data/interim/beats_iter3_plus_as2m.npz` (gitignored).
- Score: mean cosine distance to the k nearest bank embeddings, k ∈ {1, 5}.
  - `zero_shot`: bank = fold `reference_train` + `reference_validation` (other two units).
  - `enroll_k{K}_d{d}`: bank = `enroll` rows with draw d, rank < K. `+ref` variants add the reference bank.
- Variants: `beats_knn1`, `beats_knn5` (zero_shot + enroll), `beats_knn1+ref`, `beats_knn5+ref` (enroll only).
- Guards in code: aborts if the folds mention id_06, or if any target_test path is in a bank.
  No normalization, thresholds or hyperparameters are fit; k ∈ {1,5} is fixed by the protocol.

Code: `ml/src/pulsecheck_ml/research/beats_knn.py`; tests `ml/tests/test_beats_knn.py`.

## Weights provenance
- Official source (microsoft/unilm `beats/README.md`) links only OneDrive share URLs; the
  OneDrive API direct-download conversion returned HTTP 401, so the official file could
  not be fetched non-interactively.
- Used the widely used Hugging Face mirror `lpepino/beats_ckpts` (MIT tag), pinned revision
  `5b53b0404df452a3a607d7e67687227730e5bad1`:
  `https://huggingface.co/lpepino/beats_ckpts/resolve/5b53b0404df452a3a607d7e67687227730e5bad1/BEATs_iter3_plus_AS2M.pt`
- SHA-256 `d43cbfad4d7b56381c061d7a24774f908d4d94c72961f6eb1d9090ff18cd8d34`
  (361 499 833 bytes; equals the mirror's LFS oid). Loaded with `torch.load(weights_only=True)`.
  **Not verified byte-identical to Microsoft's OneDrive file** (no official hash is published).
- Licence: BEATs code and checkpoints are released by Microsoft under MIT (unilm `LICENSE`).
  Stored at `ml/data/weights/` in the main checkout, outside git (`*.pt` ignored).

## Vendored code and fbank choice
- `ml/src/pulsecheck_ml/research/beats/{BEATs,backbone,modules}.py` from microsoft/unilm
  (latest `beats/` commit `732d834db70ee0fc3886b4bcbcfb4ce7fb829be2`), MIT header kept, LICENSE copied.
  Only changes: relative imports, and `torchaudio.compliance.kaldi` replaced by
  `beats/kaldi_fbank.py`. These three files are excluded from ruff and mypy (`pyproject.toml`).
- **Choice: reimplemented the Kaldi fbank in torch; torchaudio not added.** Verified in a
  throwaway isolated env (`uv run --isolated --no-project` with torch 2.11.0+cpu and
  torchaudio 2.11.0+cpu, nothing added to the project) against
  `torchaudio.compliance.kaldi.fbank` with BEATs' arguments: max abs difference **0.0** on
  3 s Gaussian noise and on two MIMII clips (fan id_00 abnormal 00000003, pump id_02 normal 00000000).

## Commands run
```
git merge --ff-only b8c2c17            # worktree started at 7996bd1, behind the stated base
export UV_CACHE_DIR=C:/Users/USER/Desktop/acousticproject/.cache/uv
uv sync --all-packages --extra cu128
uv run python -m pulsecheck_ml.research.beats_knn ...   # see rerun command; 3840 clips embedded on cuda:0, 20 % memory cap, batch 4
uv run python -m pulsecheck_ml.evaluation.attempt4 score ml/data/manifests/attempt4-folds.csv docs/phases/attempt4/A-scores.csv --output docs/phases/attempt4/A-metrics.json
uv run python scripts/tasks.py check   # first run failed: pnpm missing in worktree; passed after pnpm install with main .tools on PATH
```
The scoring step was run twice (second time from cache); both CSVs had SHA-256
`5904f0953fc51be529cac9c7b7890dd5e77fba20fd1ea87af38f9c276056d4e3`.

## Results (from A-metrics.json, ROC-AUC)
Zero-shot (the gate mode):

| type | variant | mean AUC | min fold | mean TPR@0.1 | id_00 | id_02 | id_04 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fan | beats_knn1 | 0.532 | 0.434 | 0.227 | 0.664 | 0.498 | 0.434 |
| fan | beats_knn5 | 0.543 | 0.434 | 0.210 | 0.654 | 0.540 | 0.434 |
| pump | beats_knn1 | 0.728 | 0.314 | 0.640 | 0.876 | 0.994 | 0.314 |
| pump | beats_knn5 | 0.736 | 0.346 | 0.647 | 0.871 | 0.992 | 0.346 |

No zero-shot variant has every fold > 0.5, so under the selection rule method A is not
carried forward for either type. id_04 is below 0.5 for both types (95 % CI upper bounds
0.511/0.505 fan, 0.392/0.428 pump).

Enrollment (secondary, mean over folds and 5 draws), best variant per K:
fan K=5 `beats_knn1` 0.834, K=10 `beats_knn1` 0.859, K=50 `beats_knn1` 0.888;
pump K=5 `beats_knn5` 0.975, K=10 `beats_knn5` 0.978, K=50 `beats_knn1` 0.986.
`+ref` variants are within 0.003 of enroll-only, i.e. the target's own clips dominate the nearest neighbours.

## Failures and fixes
- Worktree at 7996bd1 lacked the protocol; fast-forwarded to b8c2c17.
- OneDrive download → HTTP 401; used the pinned HF mirror (above).
- Unit test expectation error in my kNN test (wrong hand-computed value); test fixed, code unchanged.
- mypy strict: two errors in `beats_knn.py` (Any return, untyped vendored call); fixed with a typed local and a scoped `type: ignore`.

## Deviations
- Weights from a third-party mirror rather than Microsoft's OneDrive (hash recorded, not officially verifiable).
- Vendored files exempted from lint/typecheck.

## Rerun (clean checkout, audio + weights present; run from repo root)
```
export UV_CACHE_DIR=.cache/uv && uv sync --all-packages --extra cu128 && uv run python -m pulsecheck_ml.research.beats_knn ml/data/manifests/attempt4-folds.csv --audio-root ml/data/raw/mimii --weights ml/data/weights/BEATs_iter3_plus_AS2M.pt --weights-sha256 d43cbfad4d7b56381c061d7a24774f908d4d94c72961f6eb1d9090ff18cd8d34 --cache ml/data/interim/beats_iter3_plus_as2m.npz --output docs/phases/attempt4/A-scores.csv
```
(Delete the cache file to force re-embedding. GPU float32 results may differ in the last digits from a CPU run.)

## Follow-up: pump id_04 zero-shot inversion diagnostics (2026-12-17)
Code: `ml/src/pulsecheck_ml/research/beats_diag.py`. Labels are used only to describe
scores; no score was changed. Metrics below are copied from the central scorer's
`A-metrics.json` (same scores file, SHA-256 5904f095…). I did not rerun the scorer on a subset.

**1. Clip sets.** Pump/id_04 `target_test` = 208 clips (108 normal, 100 abnormal). All 62
variant×mode groups for this fold in A-scores.csv have a path set equal to the folds' set
(`all_modes_identical_clip_set_equal_to_folds: true`). `score_rows` builds one sorted query list per
fold and scores it against every bank, so zero_shot and enroll modes use the same 208 clips.

**2. Determinism.**
- New process, scored from the cached embeddings, written to a temp CSV: SHA-256 identical to the
  committed A-scores.csv (max |Δ| = 0).
- New process with a fresh temp cache (no reuse), re-embedding the whole pump/id_04 fold on
  cuda:0: 1,257 clips (864 reference + 208 test + 185 unique enroll). Rescored, then compared with
  A-scores.csv over all 62 groups: max |Δscore| = 7.0e-8, which is about the CSV's 8-decimal rounding.

**3. Figures** (`docs/phases/attempt4/figures/`):
- `A-pump-id_04-scores.png`: healthy and faulty histograms, zero_shot and enroll_k5 d0–d4, knn1 and knn5.
- `A-pump-context-zero-shot-scores.png`: zero_shot for pump id_00 and id_02.
- `A-pump-id_04-pca.png`: PCA fit on the fold's 864 reference embeddings only.
  - Plotted points: reference id_00 and id_02 normals, id_04 test normal and abnormal, and id_04
    enrollment clips (rank < 5, all draws).
  - What the plot shows: id_00 reference forms a separate cluster along PC1. id_04 test clips sit
    next to one id_02 cluster. id_04 normals and the enrollment clips overlap each other. id_04
    abnormals sit between them and the id_02 reference points.

**4. pump/id_04 per draw** (central scorer; n normal/abnormal = 108/100 in every row)

| variant | mode | ROC-AUC [95% CI] | TPR@FPR=0.1 |
| --- | --- | --- | --- |
| beats_knn1 | zero_shot | 0.314 [0.244, 0.392] | 0.070 |
| beats_knn1 | enroll_k5_d0 | 0.966 [0.940, 0.987] | 0.910 |
| beats_knn1 | enroll_k5_d1 | 0.979 [0.960, 0.993] | 0.930 |
| beats_knn1 | enroll_k5_d2 | 0.963 [0.936, 0.983] | 0.900 |
| beats_knn1 | enroll_k5_d3 | 0.968 [0.941, 0.988] | 0.910 |
| beats_knn1 | enroll_k5_d4 | 0.981 [0.965, 0.993] | 0.920 |
| beats_knn5 | zero_shot | 0.346 [0.272, 0.428] | 0.090 |
| beats_knn5 | enroll_k5_d0 | 0.962 [0.937, 0.982] | 0.910 |
| beats_knn5 | enroll_k5_d1 | 0.981 [0.962, 0.994] | 0.930 |
| beats_knn5 | enroll_k5_d2 | 0.950 [0.919, 0.975] | 0.900 |
| beats_knn5 | enroll_k5_d3 | 0.956 [0.925, 0.980] | 0.910 |
| beats_knn5 | enroll_k5_d4 | 0.973 [0.951, 0.990] | 0.910 |

Zero-shot nearest-reference-neighbour composition (reference bank = 432 id_00 + 432 id_02 clips):

| id_04 test group | n | NN1 from id_00 | NN1 from id_02 | mean NN1 cos-dist | mean of 5-NN mean dist |
| --- | --- | --- | --- | --- | --- |
| normal | 108 | 0.00 | 1.00 | 0.2937 | 0.3047 |
| abnormal | 100 | 0.00 | 1.00 | 0.2717 | 0.2885 |

Every id_04 test clip's nearest reference clip is from id_02, and the abnormal clips are on
average closer to that bank than the normal ones. That is how an inverted zero-shot AUC arises.
In line with the protocol, this is read as a mismatched healthy reference, cause still open.
This analysis does not show why id_04's faulty clips resemble id_02's healthy clips
(possible factors such as operating state or recording conditions were not tested).

Rerun (repo root, audio + weights present):
```
uv run python -m pulsecheck_ml.research.beats_diag recheck ml/data/manifests/attempt4-folds.csv docs/phases/attempt4/A-scores.csv --audio-root ml/data/raw/mimii --weights ml/data/weights/BEATs_iter3_plus_AS2M.pt --cache-tmp <fresh-path>.npz
uv run python -m pulsecheck_ml.research.beats_diag plots ml/data/manifests/attempt4-folds.csv docs/phases/attempt4/A-scores.csv --cache ml/data/interim/beats_iter3_plus_as2m.npz --figures docs/phases/attempt4/figures
```
