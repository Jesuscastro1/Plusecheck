# 0001 — Monorepo with one shared DSP package

- Status: accepted
- Date: 2026-12-16

## Context

Training and serving must preprocess audio identically.

## Decision

Use a uv workspace with packages/pulsecheck-dsp, ml and backend. Use Python 3.11 for this scaffold and one uv.lock. The frontend is a pnpm workspace member. Consumer packages explicitly depend on pulsecheck-dsp.

## Alternatives considered

Separate repositories increase drift; Poetry adds tooling without a benefit here.

## Consequences

Lock updates affect the workspace. CI tests imports and forbidden dependency directions. DSP algorithms begin in Phase 1.
