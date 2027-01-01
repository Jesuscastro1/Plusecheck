# 0006 — Honest gates and a reproducible audit trail

- Status: accepted
- Date: 2026-12-16

## Context

The user is AFK and requests a detailed action timeline and GitHub history. Remote authentication and later validation are not established.

## Decision

Write routine UTC command evidence to ignored .cache/verification and milestone evidence to docs/verification with `tasks.py <task> --record` (amended 2027-01-01), a human timeline to docs/action-log.md, and per-phase plans/reports. Use scoped Conventional Commits. Preserve the reference brief without installing its role directives as privileged instructions. Product PulseCheck and requested repository Plusecheck are distinct spellings.

## Alternatives considered

Claiming local tests establish remote CI, or treating scaffold commands as a finished app, would conceal blockers. Fabricated identity for Git commits is rejected.

## Consequences

Remote CI remains pending until publishing is possible. Later phases stay pending while the Phase 0 gate is incomplete. Always remind the user of the loud VM before a launch attempt.
