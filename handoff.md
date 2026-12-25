# PulseCheck V4.3

Start with [HANDOFF_V43.md](HANDOFF_V43.md). The earlier record below is historical.

# PulseCheck V4.1 handoff | December 22, 2026

Product PulseCheck, repository [Jesuscastro1/Plusecheck](https://github.com/Jesuscastro1/Plusecheck). Work branch `feature/pulsecheck-v4.1`. Verified recovery tag `pulsecheck-v4.0-final` at `12878d1`. Use `git log -3 --oneline` and `git status -sb` to check current revision and local changes.

## Decision

Retain V4.0 analysis and five distinct healthy recordings. The V4.1 guided profile adds optional placement guidance, microphone settings, pre-save clip review, comparisons and a descriptive timeline. Suspect and unknown machines cannot silently become verified references. Advisory differences never establish a fault.

The six-machine development candidate improved average AUC from .8867 to .9046, but regressed on the weakest unit (.7771 to .7339). Its missed fault rate was 47.93% at 5.49% false alarms. The paired AUC interval includes zero. The new event detector flagged all 60 healthy challenge clips. Keep both experimental. Phase 1 and independent V4.1 confirmation remain open. Keep DCASE and reserved DUE sections sealed.

## Resume safely

- Follow [workspace rules](AGENTS.md), the [action log](docs/action-log.md), [protocol](docs/v41/validation.md) and [V4.1 report](docs/phases/v41-report.md). Review [experiment records](experiments/v41/) before rerunning anything.
- Use `uv run python scripts/tasks.py check` and `uv run python scripts/tasks.py build`. The V4.1 guided UI also has a synthetic Chrome workflow in `tools/research/v4_smoke.cjs`.
- Before each browser launch remind the user that the target host is a loud VM. Record on the client near the asset. Background noise can invalidate comparisons. Validate HTTPS and host capabilities before remote testing. Trusted localhost only, `uv run python -m app.server`, then http://127.0.0.1:8765/.
- Preserve ignored `ml/data`, `ml/artifacts` and `.cache/v41` locally. Neither recordings nor model weights belong in Git. Three historical oversized CSVs and .claude worktrees predate this branch. Leave them intact.
- Next priority is independent healthy sessions across devices, positions and loads with documented maintenance outcomes. Do not tune a cutoff on confirmation data. Verify rights before any commercial use of research inputs or manuals.
