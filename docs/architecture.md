# Architecture status

Phase 0 establishes package boundaries, not running services.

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

See ADRs 0001–0006 and the preserved reference brief for the planned full system.
