# Phase 1 report — implementation verified, real-data gate pending

Status: **incomplete / blocked on the dataset download decision**. Phase 2 has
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
model, or robustness to household noise.

## Real-data gate

| Required result | Status |
| --- | --- |
| Real fan/pump data downloaded and verified | Pending explicit approval |
| Real per-machine AUC clearly above 0.5 | Not measured |
| Real pAUC / PR summary / histograms | Not measured |
| Two seeded real runs reproducible | Not run |
| Comparison with DCASE baseline | Reference recorded below; PulseCheck values unavailable |
| Phase 1 gate | **Not passed** |

The [DCASE 2020 Task 2 development baseline](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds)
reports averages of 65.83% AUC / 52.45% pAUC for fan and 72.89% / 59.99% for pump.
Those are context, not directly comparable results: its curated dataset and
protocol differ from our proposed original-MIMII 6 dB and held-out-ID setup.
PulseCheck has no corresponding real result yet; no superiority claim is made.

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

## Resume

1. Resolve the pending download decision and confirm enough disk space (the
   downloader conservatively requires 5x compressed size, about 89.1 GB).
2. Download/verify/extract, create the manifest and splits using README commands.
3. Train fan and pump twice with identical seed/config; record actual results.
4. Review failure cases and compare protocols honestly; pass or fail the real gate.
5. Start Phase 2 only after that gate passes and this report is updated.
