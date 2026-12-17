# Attempt 4 — combined results (lead-verified)

Protocol: `../phase-1-attempt4-protocol.md`. Folds: `ml/data/manifests/attempt4-folds.csv`
(sha256 38b6fcb8…). Every fold scores 108 normal + 100 abnormal `test_seen` clips of the
held-out dev unit. The lead recomputed every zero-shot AUC below from each agent's score
CSV against the frozen folds: all match, all clip sets are identical to the folds, and no
id_06 clip was scored. Metrics come from the central scorer.

Agent branches (not pushed, not merged): A `6a8693b` + `1a2200c`, B `ca8a7d4`,
C `6b7a99d`. Only reports, metrics, audits, figures and the small C scores are copied here.
A and B score CSVs (about 8 MB and 44 MB) stay on their branches.

## Zero-shot (gate mode): ROC-AUC per held-out dev unit

| Method / variant | Type | id_00 | id_02 | id_04 | Mean | Min fold | Mean TPR@FPR 0.1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C ae_mean (control) | fan | .601 | .320 | .778 | .567 | .320 | .323 |
| C ae_top3 | fan | .611 | .311 | .725 | .549 | .311 | .290 |
| C ae_lowband | fan | .571 | .337 | .778 | .562 | .337 | .303 |
| A beats_knn5 | fan | .654 | .540 | .434 | .543 | .434 | .210 |
| B welch_lvlnorm_knn5 (highest mean) | fan | .775 | .502 [.428, .581] | .980 | **.752** | .502 | .540 |
| B welch+env_lvlnorm_knn5 | fan | .693 | .580 [.500, .665] | .839 | .704 | .580 | .330 |
| B env_raw_knn1 | fan | .594 [.512, .669] | .624 [.552, .698] | .761 [.685, .835] | .660 | .594 | .410 |
| C ae_mean (control) | pump | .707 | .514 | .342 | .521 | .342 | .303 |
| C ae_lowband | pump | .729 | .565 | .310 | .535 | .310 | .310 |
| A beats_knn5 | pump | .871 | .992 | .346 | .736 | .346 | .647 |
| B welch_raw_knn5 (best B) | pump | .968 | .910 | .103 | .660 | .103 | .550 |

Full grids are in `A-metrics.json`, `B-metrics.json` and `C-metrics.json`.

## Enrollment (secondary, does not count toward the gate)
K = 5 healthy clips from the target unit's train split, mean over 3 folds × 5 draws:
BEATs fan .834 (knn1; per fold .67/.96/.88), pump .975 (knn5; .97/.99/.965).
B welch_raw_knn5 fan .923, pump .923. On pump id_04 (same 208 clips), BEATs knn5 scores
.346 zero-shot and .950–.981 across the 5 draws.

## Selection under the pre-registered rule
- **Pump:** no variant of any method has every fold > 0.5. id_04 is inverted for all
  methods (.02–.35). **No pump candidate, so pump cannot pass zero-shot gate (c) on this evidence.**
- **Fan:** the highest mean is B welch_lvlnorm_knn5 (.752). Its weakest fold is .502,
  which is > 0.5 literally but at chance (CI .428–.581). **Pending a user ruling** on whether
  the literal rule applies. The protocol is not changed after seeing results.

## Diagnosis of the pump id_04 inversion (cause open)
Evidence for a mismatched healthy reference:
- **BEATs nearest neighbours** (lead-verified): all 208 id_04 test clips have an id_02 clip as their nearest
  reference neighbour. Abnormals are closer (mean cosine distance 0.272) than normals (0.294).
- **Identical preprocessing:** all clips are 16 kHz, 8-channel PCM_16, 10 s, unclipped (C).
- **Not loudness:** id_04 normal vs abnormal RMS differs by 0.2 dB, and Spearman(score, RMS) is ≈ 0.1–0.2 (B, C).
- **Spectral signature:** id_04 healthy clips have a ~2.2 kHz spectral peak (centroid 2243 Hz) and
  a 99.6 Hz envelope modulation in 94 of 108 clips. Neither appears in the id_00/02 healthy
  reference clips. id_04 abnormals lack it, which puts them nearer the reference (B, C).
- **id_02 sub-clusters:** id_02's healthy clips form two clusters in the BEATs PCA (A figure).

Machine model, operating point and mounting cannot be distinguished from this data.

Fan id_02: the AE follows loudness there (abnormals 0.9 dB quieter; RMS alone gives AUC .32).
Loudness normalization helps Welch on that fold but does not help consistently.

## Rerun commands
In `A.md`, `B.md` and `C.md`.
