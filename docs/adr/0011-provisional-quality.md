# 0011 — Provisional quality rejection and honest noise uncertainty

- Status: accepted
- Date: 2026-12-16

## Context

Bad recordings must never become fault alerts. Threshold validation needs real
recordings; those data are not available yet.

## Decision

Implement the brief's provisional thresholds: 5–15 s, clipping ratio at most
0.001 at absolute amplitude 0.999, AC RMS at least -55 dBFS, and no more than
50% of roughly 50 ms frames below -60 dBFS. Reject invalid/nonfinite/empty audio.
Clip detection uses original samples; RMS and silence remove DC so a constant
offset cannot masquerade as sound. A rejection result contains reasons, no score.

Do not claim a numerical SNR from a single stationary machine recording. Always
warn that ambient noise and position need control until Phase 2 provides a
validated noise-confidence method.

## Alternatives considered

Raw RMS alone lets DC-only clips pass. A percentile-based SNR proxy can confuse a
healthy steady motor with background noise. Tuned thresholds cannot be invented.

## Consequences

Synthetic rejection fixtures test mechanics only. No Phase 2 noise-robustness
gate has passed. Future API must invoke these checks before any inference.
