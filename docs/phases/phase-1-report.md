# Phase 1 report — held-out requirement unmet

**2026-12-19 update.** Option (c) governs. Both starter types must generalize
zero-shot to fresh units. See [Attempt 4](attempt4/results.md) and the
[replay](phase-1-checkpoints.md). The user authorized exploratory Phase 2 work
in parallel. DCASE confirmation remains reserved. The following is the historical
close-out record. Its pending decision and suggestion to use id_04 are superseded.

Status (2026-12-17): **BLOCKED, user decision required.** Three of the four gate
criteria pass. The fourth ("AUC clearly above 0.5 for each starter machine type")
passes or fails depending on which evaluation split it refers to, and the written
criteria do not say. The metric gate has also failed twice under the strict
reading, which triggers the brief's stop-and-ask rule. Phase 2 has **not** started.

## Gate criteria (source of truth)

The brief, `docs/reference/PULSECHECK_AGENT_PROMPT.md:518`, says:

> **Gate:** metrics reproducible across two seeded runs (within small tolerance);
> AUC clearly above 0.5 for each starter machine type; results compared against the
> published DCASE 2020 Task 2 autoencoder baseline for the same machine types, with
> honest notes wherever we are below it; phase report written.

The plan restates it in `docs/phases/phase-1-plan.md:28`: "real per-type AUC above
chance". The evaluation section (`PULSECHECK_AGENT_PROMPT.md:516`) asks for metrics
"per machine type, per machine ID, and for the held-out ID set". That is a
*reporting* requirement with no threshold. ADR 0009 (`docs/adr/0009-splits.md:26-32`)
requires `test_seen` and `test_unseen` to be reported separately, because "pooling
seen and unseen results hides generalization failures". No document says whether
held-out-ID results are gating or exploratory, and none gives a number for
"clearly".

| # | Criterion | Decision | Evidence |
| --- | --- | --- | --- |
| 1 | Two seeded runs reproducible | **Pass** | Same-seed runs produced byte-identical checkpoints (fan `837ee78fc80f…`, pump `463a2134b113…`) and identical metrics |
| 2 | AUC clearly above 0.5 per starter type | **Blocked (ambiguous)** | Per-type `test_seen`: fan 0.70, pump 0.65 (all four seen IDs > 0.5). Held-out `test_unseen`: fan 0.34, pump 0.36. Pooled: fan 0.31, pump 0.41 |
| 3 | DCASE 2020 comparison with honest notes | **Pass** | See "DCASE comparison" below |
| 4 | Phase report written | **Pass** | This document |

**User decision (2026-12-17): (c).** Criterion 2 must include `test_unseen` per type. On Attempt 2 numbers that criterion **fails** (fan 0.34, pump 0.36), so Phase 1 stays open and Phase 2 is not started. The options as originally posed:
- (a) Per-type `test_seen`, the DCASE-style protocol: units the model was trained on, with new recordings. **Passes.** "Clearly" is still a judgment call: pump id_02 is 0.61, and fan id_00 has pAUC 0.49.
- (b) Pooled seen + unseen. **Fails.** ADR 0009 also advises against pooling.
- (c) It must include `test_unseen`. **Fails.**

If (a) is chosen, the unseen-ID result becomes a documented known limitation and
Phase 2 is ready. Under (b) or (c), Phase 1 stays open, and the next step needs a
scope decision (more machine IDs, or a classifier-based detector). Both are out of
scope for this close-out.

## Attempt 2 provenance

| Item | fan | pump |
| --- | --- | --- |
| Config | `ml/configs/ae_wide_gpu.yaml` (diff vs results.json training_config = {}) | same |
| Model | ConvAutoencoder channels (32, 64, 8), 65,001 params | same |
| Runs (seed 42, ×2) | `20261217T044835071351Z_fan_fecf743ae97580a0`, `20261217T045458974401Z_fan_fecf743ae97580a0` | `20261217T050123987856Z_pump_fecf743ae97580a0`, `20261217T050700101486Z_pump_fecf743ae97580a0` |
| Checkpoint `best.pt` SHA-256 (both runs) | `837ee78fc80f…` (full hash in eval JSON) | `463a2134b113…` |
| Epochs logged | 95 (early stop) | 100 (hit the cap; early stopping never triggered) |
| Manifest | `ml/data/manifests/splits.csv`; SHA-256 matches every run's `manifest_sha256` | same |
| Features | `ml/configs/features.yaml`, fingerprint `fecf743ae97580a0` | same |
| Device | GTX 1660 SUPER, torch 2.11.0+cu128, 20% VRAM / 0.4 duty cycle | same |

Run artifacts (weights, scores) live in the gitignored `ml/artifacts/runs/`. The
committed `docs/phases/phase-1-attempt2-eval.json` holds the full evaluation output,
including complete checkpoint hashes.

Attempt 1 (channels (8, 4), 1,021 params, `baseline_ae_gpu.yaml`; runs `…043533…`,
`…043845…` fan and `…044103…`, `…044403…` pump) is superseded. Its results are kept
in the history table below.

## Split and leakage audit (read-only, independent)

- Per family: id_00 and id_02 each have 180 train, 60 validation and 60 test_seen
  normal clips plus 100 test_seen abnormal clips. id_06 has 300 normal + 100
  abnormal, **only** in test_unseen. No abnormal clips are in train or validation.
- 0 duplicate hashes and 0 duplicate paths. No hash appears in more than one split.
  `assert_no_leakage` runs at `train.py:62`.
- A random sample of 50 files per type (seed 0) was re-hashed: 0 mismatches. Every
  training run also re-verifies all of its family's hashes (`train.py:71-73`).
- Normalization is fitted only on train-split normal clips (`train.py:79`). This is
  enforced by `fit_standardization` (`dataset.py:31-32`). Validation is used only for
  early stopping and best-checkpoint selection (`loop.py`). Test clips are scored only
  after training, and no threshold is tuned on them (ROC-AUC and pAUC need none).
- **The model had no access to any id_06 recording before scoring.** The only time
  id_06 files are opened beforehand is the SHA-256 integrity check.
- One model per family is trained on id_00 and id_02 together (`train.py:63,80`).
  The per-ID rows below are therefore a **per-ID evaluation of a shared model**. The
  gate does not ask for per-ID models, so none were trained.

## Attempt 2 metrics (per-ID evaluation of a shared model)

Metric implementation: `ml/src/pulsecheck_ml/evaluation/metrics.py`, using sklearn
`roc_auc_score`. pAUC is `roc_auc_score(max_fpr=0.1)`, i.e. McClish-standardized
partial AUC, where 0.5 means chance. The score is the mean squared reconstruction
error over a clip's patches. The table comes from `pulsecheck-evaluate`, which reloads
each `best.pt` on CPU, recomputes every test score, and checks it against the stored
`scores.json` (max relative drift: fan 2.6e-7, pump 2.8e-7). Both seeded runs give
identical rows.

| Family | Machine ID | Split | Normal | Anomalous | ROC-AUC | pAUC (FPR ≤ 0.1) |
| --- | --- | --- | --- | --- | --- | --- |
| fan | id_00 | test_seen | 60 | 100 | 0.630 | 0.493 |
| fan | id_02 | test_seen | 60 | 100 | 0.862 | 0.676 |
| fan | id_06 | test_unseen | 300 | 100 | 0.337 | 0.529 |
| pump | id_00 | test_seen | 60 | 100 | 0.721 | 0.630 |
| pump | id_02 | test_seen | 60 | 100 | 0.612 | 0.661 |
| pump | id_06 | test_unseen | 300 | 100 | 0.358 | 0.479 |

Aggregates from the same scores (`results.json` → `metrics.split` / `machine_type`):

| Family | test_seen (id_00 + id_02 pooled) | Mean of seen-ID AUCs | Pooled seen + unseen |
| --- | --- | --- | --- |
| fan | 0.701 | 0.746 | 0.308 |
| pump | 0.646 | 0.667 | 0.406 |

For fan id_06 and pump id_06, ROC-AUC is below 0.5 while pAUC is near 0.5. The
model ranks an unseen unit's normal clips as *more* unusual than its anomalies over
most of the range. Its reconstruction error mostly tracks how far a unit is from the
training units, not whether that unit is faulty. The pooled values are low because
the 300 id_06 normals dominate the pool.

### History

| Attempt | Model | fan seen IDs | fan unseen | pump seen IDs | pump unseen |
| --- | --- | --- | --- | --- | --- |
| 1 | AE (8, 4), 1,021 params, 50 epochs (no early stop) | 0.56 / 0.80 | 0.40 | 0.36 / 0.75 | 0.32 |
| 2 | AE (32, 64, 8), 65,001 params, ≤100 epochs | 0.63 / 0.86 | 0.34 | 0.72 / 0.61 | 0.36 |

## DCASE comparison

The [DCASE 2020 Task 2 development baseline](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds)
reports average AUC/pAUC of 65.83% / 52.45% for fan and 72.89% / 59.99% for pump.
Those are per-ID figures on units seen in training.
- PulseCheck's mean seen-ID AUC is 0.746 for fan (above the baseline) and 0.667 for pump (**below** it).
- pAUC is 0.585 for fan and 0.646 for pump, the mean of the per-ID values.
- These are not like-for-like:
  - Our run uses a 6 dB subset of original MIMII with 180 training clips per ID, against roughly 900 in DCASE.
  - Each ID is tested on only 60 normal + 100 abnormal clips, so the AUCs carry wide uncertainty.
  - The model is a convolutional AE on 64×32 patches, not DCASE's dense AE on 5 stacked frames.
- DCASE's baseline has no counterpart to our held-out-unit protocol.

## Reproduce

```sh
uv sync --locked --all-packages --extra cu128
uv run pulsecheck-download --download --subset --max-download-gb 5   # ~4.3 GB of selected clips
uv run pulsecheck-manifest --root ml/data/raw/mimii --output ml/data/manifests/mimii.csv
uv run pulsecheck-split ml/data/manifests/mimii.csv --output ml/data/manifests/splits.csv
uv run pulsecheck-train --config ml/configs/ae_wide_gpu.yaml --machine fan    # run twice
uv run pulsecheck-train --config ml/configs/ae_wide_gpu.yaml --machine pump   # run twice
uv run pulsecheck-evaluate ml/artifacts/runs/<fan run> ml/artifacts/runs/<pump run> \
  --output docs/phases/phase-1-attempt2-eval.json
```

The committed manifests already pin every clip's SHA-256. Regenerating them from the
same subset must reproduce `splits.csv` byte for byte, or training refuses to run.

## Verification

| Check | Result |
| --- | --- |
| `uv run python scripts/tasks.py check` | Pass: ruff, format, ESLint, Prettier, mypy (24 files), TypeScript, 39 Python + 1 frontend tests. Evidence `docs/verification/20261217T060115868738Z` |
| Evaluator re-score vs stored scores | Max relative drift ≤ 2.8e-7 across 4 runs |
| Remote CI for commits after a7dac01 | **Not verified** from this session (no GitHub CLI or API token in use) |

## Known limitations

- Held-out units score below chance without a per-asset baseline (see the metrics above).
- The data is a subset: small test sets per ID, and a single 6 dB SNR.
- The pump model hit the 100-epoch cap, so it may still be undertrained.
- The quality thresholds are provisional, and the SNR estimate is unverified.
- ONNX export, the API, the UI and device tests are later phases.
- `phase-1-plan.md` still describes the original 17.82 GB full-archive plan.
  ADR 0013 records why the subset replaced it.

## Phase 2 handoff (only after the gate decision)

The first Phase 2 task, if the gate passes, is to write `docs/phases/phase-2-plan.md`.
It should begin with this onboarding experiment, which is a version of brief §8
Phase 2 step 5.

**Question.** For a machine the model has never heard, how much does a small set of
healthy recordings from that machine help?

**Design.**
1. Pick target units the model never trained on. id_06 is already inspected, so any
   result on it is **exploratory**. For a confirmatory result, hold out a fresh unit
   (id_04 for fan or pump; this needs a small additional download, which is outside
   this task and needs user approval).
2. Before looking at any scores, split the target unit's normal clips by file hash
   with a fixed seed into:
   - a **reserved onboarding set** of K healthy clips, with K ∈ {3, 5, 10}, nested;
   - a **disjoint test set** of all remaining normals plus every abnormal clip.

   Write both splits to a committed CSV.
3. Score the same test set with three approaches:
   - **A0, zero-shot:** the shared Attempt 2 model, raw reconstruction error, thresholds from its training-normal distribution.
   - **A1, calibration only:** the same model, but z-scored against the mean and std of the K onboarding clips' errors. This is the planned per-asset baseline, brief §7.3.
   - **A2, light fine-tune (optional):** a few epochs on the K onboarding clips, using a validation fold carved from them, never from the test set.
4. Report ROC-AUC, pAUC at FPR ≤ 0.1, and, at `watch_z` = 2 and `anomaly_z` = 3, the
   false-alarm rate on test normals and the hit rate on anomalies. Give bootstrap CIs
   because the sets are small.
5. Repeat over several random draws of the onboarding set, and report the spread.

The onboarding clips must never be used for test scoring, and the test clips must
never be used for normalization, calibration, thresholds or model selection.
