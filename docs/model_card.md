# Model card — not trained

- Real-data model/version: none. Temporary synthetic fixtures train test-only models.
- Intended research scope: fans and pumps; non-commercial.
- Training data downloaded: none.
- Metrics: not measured; no AUC or robustness claims.
- GPU: CUDA training validated on a GTX 1660 SUPER with torch 2.11+cu128. CPU remains the default.
- Default compute policy: CPU until measured compatibility is known.
- Deployment: no ONNX model or runtime service exists.
- Weight redistribution: not evaluated; no weights available.

Phase 1 code records provenance, leakage-safe splits, seeds, feature config,
training-only normalization statistics and grouped metrics in research artifacts.
The generated-fixture test repeats training with the same seed and compares its
loss history and metrics exactly; this is not real-data reproducibility evidence.
Phase 2 will
add shift evaluation, quality thresholds, calibration and ONNX parity before
model cards can be placed in the runtime registry.
