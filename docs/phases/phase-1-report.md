# Phase 1 report — implementation verified, real-data gate pending

Status: **gate failed twice on real data; waiting for a user decision** (brief §1.2). Phase 2 has
not started. This is an interim report of concrete work, not a gate-pass claim.

## Implemented

- Shared WAV decoding with explicit channel selection and duration validation.
- SoXR HQ resampling, DC removal, fixed gain and typed feature configuration.
- NumPy/Torch log-Mel twins sharing constants; librosa reference tests.
- Fixed patch windows, frequency-band aggregation and provisional quality rejection.
- Official MIMII metadata inspection, checksum and size validation, download budget,
  disk-space check, safe ZIP extraction and provenance records.
- Portable CSV manifest with source hashes; file-safe splits and isolated unseen IDs.
- Small convolutional autoencoder; training-normal-only standardization; deterministic
  CPU training; early stopping; checkpoint, TensorBoard and evaluation artifacts.
- Per-type/ID/domain/protocol ROC-AUC, standardized pAUC and average precision;
  undefined single-class metrics are reported as null with a reason.
- Six additional ADRs, updated README and complete synthetic test coverage for
  the implemented paths described below.

## Verification

Evidence: `docs/verification/20261216T225707885770Z`.

| Check | Actual result |
| --- | --- |
| Ruff / format / ESLint / Prettier | Pass |
| mypy strict / TypeScript | Pass; 23 Python source files |
| Python suite | 33 tests passed |
| Frontend smoke test | 1 passed |
| NumPy ↔ Torch ↔ librosa | Five waveform lengths pass atol 3e-5, rtol 1e-5 |
| Property tests | Finite normalization and full patch coverage pass |
| Quality fixtures | Silence, quiet, clipped, short, long, nonfinite, empty and DC-only rejected |
| Synthetic repeat training | Two runs have exactly equal loss histories and grouped metrics |
| Manifest / split safety | Duplicate hashes, held-out ID leakage and path escape rejected |
| ZIP / download safety | Traversal and over-budget download rejected before data transfer |
| Remote CI for Phase 1 | Pending publication and verification |

The synthetic training test generates tones in temporary directories, runs one
epoch twice, checks checkpoint/plot creation and proves training statistics reject
non-training input. These tests do **not** establish a real-data AUC, a useful
model, or robustness to## Real-data gate

Data: a deterministic MIMII 6 dB subset (ADR 0013). Per type: id_00 and id_02 for
development (180 train / 60 val / 60 test normals + 100 abnormal each) and held-out
id_06 (300 normal + 100 abnormal). Trained on the GTX 1660 SUPER under the 20% VRAM
and 40% duty-cycle caps (observed ~35% utilization, 15 MB peak allocation).

ROC-AUC (pAUC at FPR ≤ 0.1 in brackets). Each configuration ran twice with seed 42;
the histories and metrics were **identical** across runs.

| Model | Type | id_00 | id_02 | test_seen | id_06 (unseen) | pooled |
| --- | --- | --- | --- | --- | --- | --- |
| Attempt 1: AE (8,4), 1,021 params, 50 epochs | fan | 0.56 (0.51) | 0.80 (0.58) | 0.65 | 0.40 (0.62) | 0.33 |
| | pump | 0.36 (0.52) | 0.75 (0.67) | 0.59 | 0.32 (0.48) | 0.36 |
| Attempt 2: AE (32,64,8), 65,001 params, ≤100 epochs | fan | 0.63 (0.49) | 0.86 (0.68) | 0.70 | 0.34 (0.53) | 0.31 |
| | pump | 0.72 (0.63) | 0.61 (0.66) | 0.65 | 0.36 (0.48) | 0.41 |

Interpretation:
- On known units (DCASE-style per-ID scoring), attempt 2 is above chance for every ID
  and roughly in line with the DCASE 2020 baseline averages (fan 65.8%, pump 72.9%).
  The protocol, data and subset size differ, so this is not a direct comparison.
- On the held-out unit, AUC is **below 0.5**. A model trained on other units treats
  a new unit's normal sound as more anomalous than its own anomalies. Pooled AUC is
  below 0.5 for the same reason: the 300 id_06 normals dominate the pool.
- Takeaway: generic scores don't transfer across units, which supports the planned
  per-asset baseline calibration (brief §7.3). They are not evidence that unseen-unit
  detection works.
- Attempt 1 never stopped early; attempt 2 stopped at epoch 95 (fan) and reached the
  100-epoch cap (pump).

| Required result | Status |
| --- | --- |
| Real fan/pump data downloaded and verified | Done (subset, CRC + SHA-256) |
| Two seeded real runs reproducible | Done (exactly equal) |
| AUC clearly above 0.5 per machine type | **Failed** if read as pooled or unseen; met on seen IDs in attempt 2 |
| DCASE comparison | Recorded above with caveats |
| Phase 1 gate | **Not passed**; two failures, so a user decision is needed |

ty claim is made.

## Blockers and limitations

The two selected archives total **17,817,750,669 bytes** (17.82 GB compressed).
Their official CC BY-SA 4.0 metadata and MD5 checksums were retrieved and recorded
in the plan. The brief requests approval for downloads above roughly 5 GB; the
asynchronous decision remains pending. No real audio has been downloaded.

PyTorch 2.16.0+cpu is installed; CUDA availability is false for this deliberately
CPU-only build. NVIDIA hardware was detected, but GPU training compatibility is
unverified. No CUDA/driver change was made.

The quality thresholds are provisional, SNR is explicitly unverified, and no
quality-confidence calibration has been attempted. ONNX, API, database,
recording UI, device tests, deployment and release all remain future phases.

## Resume (previous plan, superseded by the decision request)

1. Resolve the pending download decision and confirm enough disk space (the
   downloader conservatively requires 5x compressed size, about 89.1 GB).
2. Download/verify/extract, create the manifest and splits using README commands.
3. Train fan and pump twice with identical seed/config; record actual results.
4. Review failure cases and compare protocols honestly; pass or fail the real gate.
5. Start Phase 2 only after that gate passes and this report is updated.
