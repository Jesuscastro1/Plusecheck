# 0010 — Reproducible CPU convolutional autoencoder baseline

- Status: accepted
- Date: 2026-12-16

## Context

The baseline must be small, reproducible and capable of a later ONNX export.

## Decision

Two stride-2 3x3 convolutions (1→8→4 channels) and two stride-2 transpose
convolutions reconstruct standardized 64x32 patches. Use MSE, Adam (0.001),
batch size 32, seed 42, up to 50 epochs and patience 7. Restore best validation
weights. Seed Python, NumPy, Torch and shuffle generator; enable deterministic
Torch algorithms. Use CPU with two threads until GPU compatibility is tested.

Artifacts include checkpoint, TensorBoard curves, exact config, manifest hash,
normal statistics, per-recording scores, grouped ROC-AUC, standardized pAUC at
FPR 0.1, average precision and score histograms. One model family per machine type.

## Alternatives considered

Larger networks and classification-based detectors are premature before a real
baseline. GPU defaults are inappropriate while the provided GPU setting remains
ambiguous and the local driver/framework combination has not been validated.

## Consequences

Generated-fixture training tests verify reproducibility of the code path only.
Real MIMII training and DCASE comparisons remain mandatory. These checkpoints
are not deployment artifacts; ONNX export and model cards belong to Phase 2.
