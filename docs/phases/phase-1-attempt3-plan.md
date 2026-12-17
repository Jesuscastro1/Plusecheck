# Phase 1 — Attempt 3 plan (written before any Attempt 3 training or scoring)

Requested by the user on 2026-12-17: improve the model, add about 4 GB of training
data, fine-tune, fix the open Phase 1 issues, and analyse the bugs. The gate wording
decision (see `phase-1-report.md`) is **still the user's**; this attempt does not
change the criteria.

## Data
- Extra MIMII 6 dB clips (ADR 0013 range downloader):
  - `id_00` and `id_02`: 300 → 540 normal clips each.
  - New development unit `id_04`: 540 normal + 100 abnormal clips.
  - Fan and pump both. 2,240 new clips, 4.14 GB.
  - Abnormal counts for `id_00`/`id_02` stay at 100.
  - `id_06` is untouched: no new clips, still held out.
- The larger samples contain every clip from the earlier one. Python's
  `random.sample` uses its pool algorithm here, so the same seed gives the same
  first picks; this was checked against `provenance.json`.
- Splits come from `pulsecheck-split --base ml/data/manifests/splits-phase1.csv`.
  Every Phase 1 assignment is preserved, and only new clips are assigned:
  - New normals top validation and `test_seen` up to 20% each of the unit's normals;
    the rest go to training.
  - `id_04` is split 20/20/60, with its abnormal clips in `test_seen`.
  - So the Phase 1 test clips form a subset of the new test sets, and no Attempt 2
    test clip can enter Attempt 3 training.

## Variants (pre-registered)
| Variant | Config | Start | LR | Epoch cap / patience |
| --- | --- | --- | --- | --- |
| 3-FT | `ae3_finetune_{fan,pump}_gpu.yaml` | Attempt 2 checkpoint | 3e-4 | 200 / 15 |
| 3-S | `ae3_scratch_gpu.yaml` | random init (seed 42) | 1e-3 | 200 / 15 |

Both variants use AE (32, 64, 8), the same features, and the same GPU caps (20% VRAM,
0.4 duty cycle). Each runs twice per family to check reproducibility.

## Selection rule (fixed now, before looking at any test result)
For each family, the **Attempt 3 candidate** is the variant with the lower best
*validation* loss. Both variants share the same training statistics, so their
validation losses are comparable. Test results cannot change this choice.

Both variants are reported on every split anyway.

## Reporting
- **Primary score:** clip-mean patch MSE, unchanged.
- Tables per family × machine ID × split, on two test sets:
  1. The extended test set.
  2. The **Phase 1 test subset**, for a like-for-like comparison with Attempt 2.
- `id_06` stays exploratory: it was already inspected in Phase 1.
- Gate decisions remain the user's.
