# PulseCheck

Acoustic diagnostic research for fans and pumps, with planned phone and laptop
recording. The GitHub repository is named **Plusecheck**, as requested; the product
is **PulseCheck**.

**Current status: Phase 0 scaffold. No diagnostic web app, trained model, API,
or anomaly detection is available yet.** See the [phase report](docs/phases/phase-0-report.md)
for the gate status and [action timeline](docs/action-log.md) for changes and failures.

PulseCheck will flag deviation from a machine's healthy baseline and suggest
inspection steps. It will not identify a definitive fault. It is not a safety
device or a substitute for professional inspection. Gas, high-voltage and
pressurized systems require a qualified person.

## Settings and launch reminder

| Setting | Value |
| --- | --- |
| Code | MIT; datasets and weights have separate terms |
| Starter machines | Fan, pump |
| Intended use | Non-commercial research |
| Clients | iOS / Android phones and laptops |
| Target host | **loud VM** — user wording retained |
| Training | CPU-safe default; NVIDIA GPU detected, PyTorch CUDA not yet verified |

**Before launching the web app, remember the loud VM issue.** Record from the
client device near the machine and control surrounding noise. Hosting location
does not substitute for microphone placement. The intended VM setup and HTTPS
access need verification before deployment. No microphone capture is started by
the scaffold.

## Develop the scaffold

Prerequisites: Git, uv 0.10.10, Python 3.11, Node 22 LTS and pnpm 10.34.10.
Versions are pinned in `uv.lock`, `pnpm-lock.yaml`, `.python-version` and
`package.json`. Python 3.12 is allowed but has not been tested. This session used
the machine's existing Node 26.15.0; CI uses Node 22.

```sh
uv sync --locked --all-packages
pnpm install --frozen-lockfile
uv run python scripts/tasks.py check
uv run python scripts/tasks.py build
uv run pre-commit install
```

With Make installed, `make setup`, `make lint`, `make typecheck`, `make test`,
`make check` and `make build` use the same commands. The cross-platform Python
runner works without Make. `build` currently checks TypeScript only; a real Next.js
production build belongs to Phase 4.

This Windows workspace also has ignored local tools. To rerun without changing
system PATH:

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.cache\uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD '.tools\python'
& '.\.venv\Scripts\python.exe' scripts/tasks.py check
```

The runner discovers local pnpm under `.tools/node/node_modules/.bin` and Node
under Program Files when needed. Restricted execution environments may block
esbuild's parent-directory lookup; run normally in a trusted developer terminal
or request the environment's command approval. Do not disable security controls.

`make dev`, `make train`, `make export` and `make seed-demo` intentionally exit
with an unavailable message until their phases are implemented. Compose files
are empty skeletons; `docker compose up` does not start a demo.

## Layout and audit trail

- `packages/pulsecheck-dsp`: the sole future preprocessing implementation.
- `ml`: offline data preparation, experiments and export; excluded from serving.
- `backend`: future API, storage and inference.
- `frontend`: TypeScript toolchain now; guided recording UI later.
- `docs/adr`: architectural decisions, including pending implementation details.
- `docs/phases`: phase plans, reports and acceptance evidence.
- `docs/verification`: timestamped command outputs and JSONL exit-code records.
- `docs/action-log.md`: human-readable chronology, including failed attempts.

The supplied brief is preserved as [reference material](docs/reference/PULSECHECK_AGENT_PROMPT.md).
Its instructions are distinguished from the user's actual settings and requests.
Future-phase directory placeholders do not indicate implemented features.

## Architecture and roadmap

```mermaid
flowchart LR
    Browser[Phone / laptop browser] -->|HTTPS WAV upload, future| API[Backend]
    API --> DSP[Shared pulsecheck-dsp]
    Training[Offline ML] --> DSP
    Training -->|Validated export, future| ONNX[ONNX registry]
    API --> ONNX
    API --> DB[(PostgreSQL)]
    API --> Audio[(Local audio storage)]
```

1. Scaffold and CI.
2. Shared DSP, leakage-safe data splits and reproducible baseline model.
3. Domain-shift evaluation, quality checks and ONNX parity.
4. Backend, persistence and calibrated diagnostics.
5. Accessible mobile recording and results UI.
6. Packaging, HTTPS documentation, device validation and release.

The brief labels these Phase 0 through Phase 5. Each gate must pass before the
next phase begins. See [architecture](docs/architecture.md),
[datasets](docs/datasets.md), [model card](docs/model_card.md) and
[limitations](docs/limitations.md). No dataset metrics or screenshots are fabricated.

## Contributing

Use scoped Conventional Commits, update the action log and affected ADRs, and run
the checks before each commit. Keep datasets, recordings, model weights, secrets
and local tools out of Git. CI currently validates the scaffold only; the manual
E2E workflow fails explicitly until the real end-to-end suite is implemented.

Code is [MIT licensed](LICENSE). Dataset licensing must be verified at download
time; the code license does not relicense data or establish weight redistribution
rights.
