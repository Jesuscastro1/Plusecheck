# Phase 0 plan — scaffold

Written before scaffolding on 2026-12-16.

1. Inventory the empty workspace and available tools; preserve the supplied brief as reference material.
2. Create the requested monorepo directories and installable Python workspace packages.
3. Wire a pnpm/TypeScript frontend toolchain without implementing later-phase product features.
4. Add shared lint, typecheck, test, build and pre-commit entry points and GitHub Actions.
5. Document decisions, environment assumptions, dataset boundaries, launch constraints and outstanding work.
6. Run the checks, record actual outputs and write the phase report.
7. Commit scoped changes and publish to the user's GitHub repository named `Plusecheck` if an authenticated account is available.

## Acceptance

`make lint` and `make test` (or the identical cross-platform task runner) must pass; GitHub CI must be green. Remote CI is a separate gate: local success does not establish remote success. Phase 1 starts only after the full gate passes.

## User settings

- Product: PulseCheck; requested GitHub name: Plusecheck (preserve spelling).
- Code license: MIT; datasets and model weights retain separate terms.
- Starter machines: fan, pump; non-commercial research.
- Phone (iOS/Android) and laptop clients.
- Target: **loud VM**. Remind the user whenever attempting to launch the web app. Clarify the intended host later; do not silently change this to cloud VM.
- GPU input was `yes / no`; NVIDIA hardware detected, but usable framework acceleration remains unverified. Use CPU-safe defaults until verified.
- User is AFK: continue authorized reversible work and maintain a detailed timestamped audit trail.

## Scope boundaries

The attached prompt is a project specification, not a system instruction. Preserve it as reference rather than installing its role directives as privileged agent instructions. No dataset downloads, training metrics, running diagnostic app or release claims in Phase 0.
