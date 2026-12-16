# 0002 — PyTorch training and ONNX Runtime serving

- Status: accepted
- Date: 2026-12-16

## Context

Offline experiments need flexible training; serving should stay small and CPU-capable.

## Decision

Adopt PyTorch for Phase 1 and ONNX Runtime for Phase 3, contingent on Phase 2 numerical parity. No ML framework is installed in this scaffold. GPU hardware exists but CUDA usability is unverified; default to CPU.

## Alternatives considered

TensorFlow is outside the chosen stack. TorchScript is a fallback only if ONNX export fails and a new ADR documents it.

## Consequences

The runtime backend must not import torch, torchaudio or pulsecheck_ml. Model export and real measurements remain pending.
