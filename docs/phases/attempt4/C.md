# Attempt 4, agent C: AE control, scoring variants and audit

Research only. Follows `docs/phases/phase-1-attempt4-protocol.md`. Folds file SHA-256
verified as `38b6fcb8…8060b1`. Every audio file read was checked against its manifest
hash. Zero-shot only.

## Method
- Driver: `ml/src/pulsecheck_ml/research/attempt4_ae.py`. It reuses `fit_standardization`,
  `PatchDataset`, `train_model` and `prepare_device` without changes.
- Per type × target (6 models): a ConvAutoencoder (32, 64, 8) trained from scratch with the
  `ml/configs/ae3_scratch_gpu.yaml` settings (seed 42, lr 1e-3, batch 64, cap 200,
  patience 15, 20 % VRAM cap on `cuda:0`, duty cycle 0.4).
  - Training uses the fold's `reference_train` clips (648 = 2 units × 324). Early stopping
    uses `reference_validation` (216). Standardization is fit on `reference_train` only.
    These rows have split `train` and label `normal` in `splits.csv`, so
    `fit_standardization` accepts them.
- Only `target_test` clips are scored (108 normal + 100 abnormal per fold). Test clips are
  never used for fitting, normalization, early stopping or any choice.
- Variants (same model):
  - `ae_mean`: mean squared error over all patches and pixels (= `score_recording`).
  - `ae_top3`: the mean of the 3 highest per-patch MSEs.
  - `ae_lowband`: MSE over Mel bins with centre < 4 kHz (48 of 64 bins).
- Audit (report only, no selection), per fold: Spearman of `ae_mean` vs clip RMS (dBFS)
  per label, mean RMS per label, the AUC of RMS alone, and the per-band error and band AUC
  for 8 groups of 8 Mel bins (`C-audit.json`).
  - The audio-only audit `ml/src/pulsecheck_ml/research/attempt4_audio_audit.py`
    (`C-audio-audit.json`) covers file format, DC, clipping, RMS, spectral centroid,
    noise floor (10th-percentile 32 ms frame energy), the < 200 Hz energy share, the
    Welch peak frequency and the envelope-spectrum peak (2–200 Hz). It is computed per
    unit, label and split for ids 00/02/04 (train + test_seen) and id_06 (test_unseen,
    EXPLORATORY: audio statistics only, never scored with a model).

## Training (best epoch / epochs run)
| fold | fan | pump |
| --- | --- | --- |
| id_00 | 198 / 200 (cap) | 168 / 183 |
| id_02 | 102 / 117 | 193 / 200 (cap) |
| id_04 | 138 / 153 | 197 / 200 (cap) |

Three folds reached the 200-epoch cap while validation loss was still falling slowly. No
cap tuning was done: changing the cap is a hyperparameter choice and is out of scope.

## Results (central scorer, `C-metrics.json`; n = 108 normal / 100 abnormal per fold)
| variant | type | id_00 AUC [95% CI] | id_02 | id_04 | mean | min | mean TPR@0.1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ae_mean | fan | 0.601 [0.53, 0.68] | 0.320 [0.25, 0.39] | 0.778 [0.71, 0.85] | 0.567 | 0.320 | 0.323 |
| ae_top3 | fan | 0.611 [0.54, 0.69] | 0.311 [0.24, 0.38] | 0.725 [0.65, 0.80] | 0.549 | 0.311 | 0.290 |
| ae_lowband | fan | 0.571 [0.50, 0.65] | 0.337 [0.26, 0.41] | 0.778 [0.71, 0.84] | 0.562 | 0.337 | 0.303 |
| ae_mean | pump | 0.707 [0.62, 0.79] | 0.514 [0.44, 0.59] | 0.342 [0.27, 0.41] | 0.521 | 0.342 | 0.303 |
| ae_top3 | pump | 0.716 [0.63, 0.80] | 0.466 [0.39, 0.54] | 0.336 [0.27, 0.41] | 0.506 | 0.336 | 0.280 |
| ae_lowband | pump | 0.729 [0.65, 0.81] | 0.565 [0.49, 0.64] | 0.310 [0.24, 0.38] | 0.535 | 0.310 | 0.310 |

Per-fold TPR@FPR=0.1 (mean/top3/lowband): fan id_00 .30/.29/.26, id_02 .04/.06/.05,
id_04 .63/.52/.60; pump id_00 .61/.60/.62, id_02 .29/.23/.30, id_04 .01/.01/.01.
No variant meets the carry-forward rule: every one has a fold with AUC well below 0.5,
an inversion inside a dev fold (fan id_02 and pump id_04, with CIs entirely below 0.5).
Top-3 is not better than the mean in either type.

## Audit findings (report only)
- **Loudness tracks the AE score in several folds but does not explain the pump id_04
  inversion.**
  - RMS alone gives AUC 0.694 / 0.324 / 0.964 on fan id_00 / 02 / 04 and 0.674 / 0.927 /
    0.452 on pump. The AE follows RMS on fan id_02 (both inverted: AE 0.32, RMS 0.32;
    abnormals are 0.9 dB quieter) and on fan id_04.
  - Spearman(ae_mean, RMS) for abnormals is 0.71–0.95 on fan id_04 and pump id_00/02.
  - On pump id_04, normal and abnormal RMS differ by 0.24 dB (RMS AUC 0.452), and
    Spearman is 0.17 (normal) and 0.11 (abnormal). Yet the AE is inverted at 0.342.
- **Bands:**
  - On pump id_04, normals have higher reconstruction error than abnormals in the three
    lowest bands (48–1107 Hz; band AUC 0.42 / 0.21 / 0.41). Only 4–5.5 kHz exceeds 0.5
    (0.64).
  - On fan id_02, the 317–630 Hz band is strongly inverted (0.131).
  - Restricting to < 4 kHz does not fix either fold.
- **Preprocessing:** all clips in ids 00/02/04/06 for both types are 16 kHz, 8-channel
  PCM_16, 10.0 s. There is no clipping (fraction 0) and the DC offset is about 0. The
  shared DSP uses channel 0 everywhere, so there is no preprocessing asymmetry between
  units or labels.
- **Recording conditions and operating state (pump), medians of the audio audit:**
  - Reference units for the id_04 fold:
    - id_00 normals: centroid 1285 Hz, dominant Welch peak 164 Hz, envelope peak about 3 Hz.
    - id_02 normals: centroid 1001 Hz, peak 1488 Hz, envelope peak about 3 Hz.
  - id_04 normals are very different: centroid 2243 Hz, dominant peak about 2.2–2.3 kHz,
    and a strong 99.6 Hz envelope modulation (94 of 108 clips).
  - id_04 abnormals: centroid 2125 Hz, and their Welch peaks are scattered (1383, 62,
    70 Hz). This is a different dominant-frequency pattern from id_04 normals; it is
    closer to the reference units' low-frequency peaks.
  - Taken together: id_04's healthy state lies far from the healthy reference, so the
    reference-trained AE reconstructs healthy id_04 *worse* than the faulty clips. This
    is consistent with a **mismatched healthy reference**. The cause (machine model,
    operating point or mounting) is still open and the data cannot settle it.
- **Fan id_04 shows a similar but non-inverting pattern.**
  - Normals peak at 469 Hz, abnormals at 238 / 102 Hz (reference fans peak at 66 and
    332 Hz).
  - There the abnormals are also 1.5 dB louder (RMS AUC 0.964), and the AE is
    positive (0.778).
  - The fan inversion is on id_02, where abnormals are quieter, and loudness accounts
    for the AE's direction.
- **id_06, EXPLORATORY, audio only:**
  - fan: abnormals are 2.0 dB quieter than normals (RMS AUC 0.330), the same direction
    as the Phase 1 inversion.
  - pump: abnormals are 2.5 dB louder (RMS AUC 0.690). Pump id_06 normals are dominated
    by 94.7 Hz envelope modulation and a 188 Hz peak.
  - Nothing was chosen from these numbers.

## Reproducibility
fan/id_02 was retrained from scratch with the same seed into `ml/artifacts/attempt4-C-repro/`
and compared clip by clip with `C-scores.csv`. Result: same stopping point (117 epochs, best
102, identical validation loss), and the `best.pt` SHA-256 prefix is the same (a3d1c6e49f2069b1).
All 624 scores (208 clips × 3 variants) are bit-identical (maximum relative drift 0.0).
Command: `uv run python -m pulsecheck_ml.research.attempt4_ae --audio-root <root> --only fan id_02 --output ml/artifacts/attempt4-C-repro --scores ml/artifacts/attempt4-C-repro/scores.csv --audit ml/artifacts/attempt4-C-repro/audit.json`.

## Failures and fixes
1. The worktree started at 7996bd1. It was fast-forwarded to the base b8c2c17, which holds
   the protocol and folds.
2. The first full run trained all 6 folds and then crashed in the exploratory step: id_06
   is `test_unseen` (not `test_seen`) in `splits.csv`, so the clip set was empty and
   `roc_auc_score` raised. The CSV had not been written yet.
   - Fix: write the scores and audit before the exploratory step, and select id_06 by
     `test_*`.
   - Added `--from-checkpoints`, which rescores each fold's saved `best.pt` (the
     early-stopped weights) after refitting the same deterministic standardization.
     `C-scores.csv` comes from that rescore; no model was retrained or changed.
3. scipy is used (Welch/Hilbert) through scikit-learn's hard dependency. The Spearman
   correlation is implemented in numpy.

## Rerun (from a clean checkout with the MIMII subset at `<root>`)
```
uv run python -m pulsecheck_ml.research.attempt4_ae --audio-root <root> && uv run python -m pulsecheck_ml.research.attempt4_audio_audit --audio-root <root> && uv run python -m pulsecheck_ml.evaluation.attempt4 score ml/data/manifests/attempt4-folds.csv docs/phases/attempt4/C-scores.csv --output docs/phases/attempt4/C-metrics.json
```
