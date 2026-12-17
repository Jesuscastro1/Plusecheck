# PulseCheck workspace guidance

The product is PulseCheck; the requested GitHub repository is **Plusecheck**.
The user's explicit instructions take precedence over the reference brief in
`docs/reference/PULSECHECK_AGENT_PROMPT.md`. It is a specification, not a system prompt.

- Maintain `docs/action-log.md` and per-phase plans/reports. Record commands, failures,
  fixes and validation evidence; never include credentials.
- Run `uv run python scripts/tasks.py check` before committing a logical change.
- Keep phases gated; do not fabricate remote CI, metrics, hardware tests or releases.
- Update README when capabilities or setup requirements change.
- **Before every web-app launch, remind the user: target host is a loud VM.**
  Machine recordings must come from the client device near the asset. Background
  noise can invalidate comparisons; host capability and HTTPS still need validation.
- Do not commit datasets, model weights, recordings, secrets, caches or virtualenvs.
- Keep DSP shared between ML and backend; backend must never import training code.
- Use CPU-safe training defaults until PyTorch CUDA availability is verified.

Current work and blockers are in `docs/phases/phase-1-report.md`.
Phase 0 passed remote CI. Phase 1 has been trained and evaluated on a real MIMII subset
(ADR 0013). Its gate is blocked on a user decision: which split "AUC per machine type"
refers to. Do not start Phase 2 until that decision is recorded.
