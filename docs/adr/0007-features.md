# 0007 — Feature configuration and parity

- Status: accepted
- Date: 2026-12-16

## Context

Training and serving need the same measurable feature contract.

## Decision

Use 16 kHz; 1024-point periodic Hann windows; 512-sample hop; no centered STFT
padding; 64 HTK Mel triangles spanning 20–8000 Hz with area normalization;
natural-log power plus 1e-10. Inputs shorter than one FFT are zero-padded.
Patches are 32 frames with hop 16; only a final incomplete patch is edge-padded.
All outputs are float32. Config serialization produces a stable SHA-256 fingerprint.

The Torch twin uses the same NumPy-built filterbank and window definition.
Librosa is a parity-test dependency only. Tests compare with atol 3e-5 / rtol 1e-5.

## Alternatives considered

Slaney Mel frequency spacing is valid but a different feature contract. Centered
STFT padding changes time alignment. Per-library defaults risk subtle drift.

## Consequences

Config is frozen and validated; changing it requires retraining and new artifacts.
Band summaries are low 20–500, mid 500–2000 and high 2000–8000 Hz. Exact
time-highlight reconstruction and ONNX parity remain later-phase work.

Reference: https://librosa.org/doc/main/generated/librosa.filters.mel.html
