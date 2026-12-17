# 0013 — Range-downloaded MIMII subset and capped GPU training
- Status: accepted
- Date: 2026-12-16

## Context
The full MIMII 6 dB fan and pump archives are 17.82 GB. The user asked for the
least data that still gives meaningful results, and for GPU training that uses
only a low share of their GTX 1660 SUPER (6 GB). End-user devices (phones,
laptops) have little compute, but they only record audio; training and scoring
happen elsewhere.

## Decision
- **Subset download.** `pulsecheck-download --subset` reads the remote ZIP
  index with HTTP Range requests and extracts only selected members. Per machine
  type: `id_00` and `id_02` for development, `id_06` held out (last sorted ID,
  as `splits.py` requires), 300 normal + 100 abnormal clips per ID, sampled with
  a fixed seed. Around 2,400 clips, about 4.3 GB compressed. After the 60/20/20 split,
  that gives ~360 training normals (~7k patches) per type, plenty for a
  ~1k-parameter autoencoder.
- **Integrity.** The ZIP CRC-32 is checked per member as it is extracted, and
  each file's SHA-256 is recorded in `provenance.json`. The manifest then pins
  those hashes. The published whole-archive MD5 cannot be verified on a partial
  download.
- **PyTorch builds.** The CPU and CUDA builds come from conflicting uv extras
  (`cpu`, `cu128`). CI uses `cpu`. The newest torch on the cu128 index is
  2.11.0, while the CPU build is 2.16.0.
- **GPU caps.** `ml/configs/baseline_ae_gpu.yaml` sets
  `torch.cuda.set_per_process_memory_fraction(0.2)` (validation rejects values
  above 0.5) and `gpu_duty_cycle: 0.4`, which sleeps after each batch for
  `busy * (1/duty - 1)`, so the GPU is busy at most ~40% of wall time. It also
  sets deterministic cuBLAS (`CUBLAS_WORKSPACE_CONFIG=:4096:8`) and turns off
  cuDNN benchmark.
- **Patch precompute.** `PatchDataset` computes standardized patches once and
  keeps them in RAM (~0.15 MB per clip), so the CPU isn't the bottleneck.

## Alternatives considered
- Full archives: 4x the transfer for little benefit to a tiny baseline.
- A single seen ID per type: too few units to judge seen vs unseen behaviour.
- Capping GPU compute with MPS or vendor clocks: needs admin rights and changes
  the whole system. The duty cycle affects only this process.

## Consequences
- Metrics come from a sample. Reports must state the counts, and they are not
  directly comparable to DCASE.
- Exact reproducibility holds only within one torch build and device.
- If metrics are weak and data-limited, rerun with a larger
  `--normal-per-id`. Files already downloaded are reused.
