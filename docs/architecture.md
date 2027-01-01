# Architecture status

Phase 0 established package boundaries. Phase 1 implements DSP and offline
research and remains open. A loopback-only research app (`python -m app.server`)
serves the V4 UI with SQLite storage. There is no production API or deployment.

```mermaid
flowchart TD
    FE[Frontend TypeScript] -->|Future HTTP only| BE[Backend package]
    BE --> DSP[pulsecheck-dsp package]
    ML[Offline ML package] --> DSP
```

Tests forbid backend imports of training frameworks and forbid DSP imports of
its consumers. The backend's eventual direction is routes → services →
repositories → models. Framework dependencies are added in the phases that
implement them so the scaffold does not imply functional services.

The future request flow is upload → raw-signal quality gate → shared DSP →
ONNX inference → asset calibration → non-definitive inspection checklist.
Failed recording quality must return `recording_rejected` without a score.

The shared DSP uses channel zero, SoXR HQ resampling, DC removal with fixed gain,
HTK Mel triangles with area normalization, natural-log power, and 32-frame
patches. NumPy and Torch share filterbank definitions; librosa is test-only.

Training splits files before computing statistics or patches. Every source hash
is checked again before training; per-Mel standardization uses training normals
only. A bounded per-instance patch cache avoids retaining entire datasets.

See ADRs and the preserved reference brief for the planned full system.
