# Model card — not trained

- Model/version: none.
- Intended research scope: fans and pumps; non-commercial.
- Training data downloaded: none.
- Metrics: not measured; no AUC or robustness claims.
- GPU: NVIDIA hardware detected; CUDA framework compatibility not verified.
- Default compute policy: CPU until measured compatibility is known.
- Deployment: no ONNX model or runtime service exists.
- Weight redistribution: not evaluated; no weights available.

Phase 1 will record source provenance, leakage-safe splits, seeds, feature config,
training-only normalization statistics and reproducibility results. Phase 2 will
add shift evaluation, quality thresholds, calibration and ONNX parity before
model cards can be placed in the runtime registry.
