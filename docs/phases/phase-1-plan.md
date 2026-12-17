# Phase 1 plan — DSP and research pipeline

Started after Phase 0 CI passed on 2026-12-16 at 22:48 UTC.

> **Superseded details (2026-12-17):** The user chose a range-downloaded subset
> instead of the 17.82 GB archives (ADR 0013), and GPU training under caps. Steps
> 6–7 below are historical. Current status is in `phase-1-report.md`, and Attempt 3
> is in `phase-1-attempt3-plan.md`.

1. Implement typed shared DSP: WAV decoding, deterministic resampling, fixed
   reference normalization, log-Mel, patching, quality measurements and bands.
2. Test numerical parity against librosa and a Torch implementation sharing the
   same filterbank; property-test edge cases and quality rejection fixtures.
3. Add official metadata/checksum-driven downloads with an explicit size budget,
   safe extraction, provenance manifests and leakage-safe group splits.
4. Implement a small convolutional autoencoder, training-only feature statistics,
   seeded CPU training, checkpoints, validation and grouped evaluation reports.
5. Exercise the pipeline on generated fixtures solely as software tests.
6. Download real data only after the pending 17.82 GB download decision. Train
   two reproducible runs and compare real metrics to the DCASE baseline.
7. Record actual outcomes and blockers; do not advance Phase 2 without the gate.

The official MIMII record 3384388 metadata reports CC BY-SA 4.0 and these files:

| File | Bytes | Published checksum |
| --- | ---: | --- |
| 6_dB_fan.zip | 10,158,673,161 | md5:0890f7d3c2fd8448634e69ff1d66dd47 |
| 6_dB_pump.zip | 7,659,077,508 | md5:a09ba6060c10fc09cd4c8770213b0b9f |

Source: https://zenodo.org/api/records/3384388, read 2026-12-16. No audio has been
downloaded. Download approval is pending; elapsed AFK time is not approval.

Gate: real per-type AUC above chance, honest DCASE comparison, seeded-run
reproducibility and written report. Synthetic fixture metrics cannot pass it.
