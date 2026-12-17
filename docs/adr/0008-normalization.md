# 0008 — Channel selection, resampling and normalization

- Status: accepted
- Date: 2026-12-16

## Context

Peak normalization hides loudness changes, and averaging microphones can cancel
opposite-phase sound. Dataset normalization must not leak held-out information.

## Decision

Read WAV channel zero by default, following DCASE's MIMII microphone convention.
Expose explicit channel selection for research. Use SoXR HQ for every rate
conversion, remove DC and apply fixed 0 dB reference gain. Never peak-normalize.
Compute per-Mel mean and standard deviation from training-normal frames only,
with variance floor 1e-6; save them in research results for future export.

## Alternatives considered

Stereo averaging can cancel signal. Per-clip normalization hides meaningful gain
differences. All-data normalization leaks test distribution into training.

## Consequences

Future browser capture must send the intended mono channel. Backend must reuse
these exact functions and exported statistics. Synthetic tests preserve amplitude
ratios and verify a 44.1-to-16 kHz 440 Hz tone.

References: https://python-soxr.readthedocs.io/en/stable/soxr.html and
https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds
