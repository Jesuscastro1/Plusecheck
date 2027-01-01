# PulseCheck

## V4.4 acoustic microscope research

Open a machine report to compare waveforms, zoom the signed energy map and
listen around a highlighted region. Reference playback has its own timeline.
Use a client near the machine. The target VM is loud, noise can invalidate
comparisons and host capacity and HTTPS still need validation.
The [V4.4 report](docs/phases/v44-report.md) and [handoff](HANDOFF_V44.md)
cover the separate offline experiments. Phase 1 remains open.

## V4.3 personalized monitoring research

See the [V4.3 report](docs/phases/v43-report.md) and [recovery handoff](HANDOFF_V43.md).
New enrollment selects representative audio and compares median conditions.
History tracks increases and decreases separately. Select a marked event to
hear context, adjust the band filter for increased energy or loop the clip.
Reduced energy requires listening to a separate reference. In History, restore
any other saved baseline to use it for future scans without changing saved scans.

The markers are experimental. Short clicks were missed and interference often
triggered highlights. A change score cannot establish a fault, cause or safety.
Keep five or more verified recordings where possible. The application does
not run the offline research ensemble. [Reproduction steps](docs/v43/experiment-log.md)
use existing development caches. No new model download is needed for monitoring.

Acoustic diagnostic research for fans and pumps, with planned phone and laptop
recording. The GitHub repository is named **Plusecheck**, as requested; the product
is **PulseCheck**.

**Phase 1 remains open.** The held-out zero-shot requirement applies to both
types. Historical id_06 AUC was .34 for fans and .36 for pumps. The user
authorized [exploratory Phase 2 research](docs/phases/phase-2-final-report.md)
while preserving this gate. Local tools now support matched training, enrollment,
residual maps, controlled injections and a listening dashboard. There is no
validated diagnostic model or production API.

The [Phase 2.1 corrections](docs/phases/phase-2.1-corrections.md) cover
filter checks, model-free controls, training trajectories, dense models and
event matching. The [guidance module](docs/phases/phase-2.1-user-guidance.md)
reports healthy-reference percentiles separately from experimental system
reliability. Both cause entries await human review and are hidden from users.

See the [extended research results](docs/phases/phase-2-extension.md)
for ONNX export, browser timing, blinded study preparation and the long
training queue. Models, recordings, dashboards with audio and feature
caches remain local. The portable source is in `tools/research` and
`tools/research-dashboard`.

**The target host is a loud VM.** Record on a client device close to the asset.
Background noise can invalidate comparisons. Host capability and HTTPS still
need validation. Follow the [research setup](docs/phases/phase-2-protocol.md)
to regenerate local examples. See the [action timeline](docs/action-log.md).

PulseCheck will flag deviation from a machine's healthy baseline and suggest
inspection steps. It will not identify a definitive fault. It is not a safety
device or a substitute for professional inspection. Gas, high-voltage and
pressurized systems require a qualified person.

## V4.1 guided recording research prototype

Select **V4.1 · Guided comparison** when registering a machine to review
recordings before saving them. The optional placement photo stays in the tab.
Keep the same microphone, angle, mode and position. The app compares each scan
to the first recording of the current baseline and shows a suggested timeline
of level and frequency changes. It cannot measure microphone distance or
identify the cause of a change. A level difference alone never blocks analysis.
Unknown or suspect machines require documented inspection or repair and
explicit verification before a healthy baseline can be saved.

Existing machines and API clients without a policy retain the V4.0 comparison.
New statistical models and short-event detectors remain research-only.
See the [V4.1 research plan](docs/phases/v41-plan.md) and
[evaluation protocol](docs/v41/validation.md), [measured results](docs/phases/v41-report.md)
and [handoff](handoff.md). The V4.0 storage, launch and
privacy instructions still apply.

The target host is a loud VM. Record on the client device near the machine.
Background noise can invalidate comparisons. Host capability and HTTPS still
need validation. Use a trusted local development computer for this prototype.

After installing the workspace dependencies below, run `uv run python -m app.server`
and open http://127.0.0.1:8765/ in that computer's browser. Stop with Ctrl+C.
Do not forward the port. The Python server serves the static UI directly.
Register a machine, select its actual condition, and supply 5–15 separate
10–15 second WAV clips in one mode and position. Use another clip for a scan.
Only attest to a healthy baseline after independent verification.

The app stores private scan audio, reference samples and metadata in
`.cache/monitor.sqlite3` without encryption. Each browser profile holds its
access key. Delete machines before clearing browser storage. By default the
next API request removes machines after 30 days without enrollment or scans.
Set `PULSECHECK_RETENTION_DAYS` to change this. See the
[V4 report](docs/phases/v4-report.md) for experimental results, the optional
reviewed manual catalog and field limitations. Highlights are listening aids.
No operating threshold has met the deployment targets.

`PULSECHECK_CATALOG` names an optional JSON file of reviewed manual passages. To rank
those passages with a local MPNet model, add `--extra semantic` to the `uv sync` command
below (a large download) and set `PULSECHECK_MPNET` to the model's directory. If ranking
fails, scans still finish and the server log shows the reason. This ranking has been
tested with mocks only.

`uv run python scripts/tasks.py smoke` drives this UI in installed Google Chrome with
synthetic audio and an in-memory database.

## Settings and launch reminder

| Setting | Value |
| --- | --- |
| Code | MIT; datasets and weights have separate terms |
| Starter machines | Fan, pump |
| Intended use | Non-commercial research |
| Clients | iOS / Android phones and laptops |
| Target host | **loud VM** — user wording retained |
| Training | CPU-safe default; CUDA training validated on a GTX 1660 SUPER (torch 2.11+cu128) |

**Before launching the web app, remember the loud VM issue.** Record from the
client device near the machine and control surrounding noise. Hosting location
does not substitute for microphone placement. The intended VM setup and HTTPS
access need verification before deployment. The V4 UI records only after you press
the record button and allow microphone access.

## Develop the workspace

Prerequisites: Git, uv 0.10.10, Python 3.11, Node 22 LTS and pnpm 10.34.10.
Versions are pinned in `uv.lock`, `pnpm-lock.yaml`, `.python-version` and
`package.json`. Python 3.12 is allowed but has not been tested. This session used
the machine's existing Node 26.15.0; CI uses Node 22.

```sh
uv sync --locked --all-packages --extra cpu   # or --extra cu128 on an NVIDIA GPU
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

`make dev` starts the local V4 app at http://127.0.0.1:8765/, the same as
`uv run python -m app.server`. `make export` and `make seed-demo` exit with an
unavailable message until their phases are implemented. Compose files are empty
skeletons; `docker compose up` does not start a demo. `.env.example` lists the
settings the code reads. Nothing loads `.env` automatically.

## Phase 1 research workflow

PyTorch comes from an explicit extra: `--extra cpu` (CI and laptops, torch 2.16 CPU)
or `--extra cu128` (NVIDIA GPU, torch 2.11+cu128, the newest build on that index).
GPU training was validated on a GTX 1660 SUPER (6 GB). `ml/configs/baseline_ae_gpu.yaml`
deliberately uses a small share of the GPU: at most 20% of VRAM
(`gpu_memory_fraction`, capped at 0.5 by validation) and a duty cycle that sleeps
between batches so the GPU is busy at most ~40% of the time (`gpu_duty_cycle`).
Same-seed runs reproduce exactly only on the same torch build and device.

Inspect the dataset metadata without downloading audio:

```sh
uv run pulsecheck-download
```

The full 6 dB fan and pump archives are 17.82 GB. PulseCheck instead uses
`--subset`, which reads each archive's ZIP index with HTTP range requests and
fetches only a deterministic sample: machine IDs `id_00`, `id_02` (development)
and `id_06` (held out), 300 normal + 100 abnormal clips per ID, about 4.3 GB in
total. Each member's ZIP CRC-32 is verified on extraction and each file's SHA-256
is written to `provenance.json` (the whole-archive MD5 cannot be checked on a
partial download).

```sh
uv sync --locked --all-packages --extra cu128
uv run pulsecheck-download --download --subset --max-download-gb 5
uv run pulsecheck-manifest --root ml/data/raw/mimii --output ml/data/interim/mimii-local.csv
uv run pulsecheck-split ml/data/interim/mimii-local.csv --output ml/data/interim/splits-local.csv
uv run pulsecheck-train --config ml/configs/baseline_ae_gpu.yaml --machine fan --manifest ml/data/interim/splits-local.csv
uv run pulsecheck-train --config ml/configs/baseline_ae_gpu.yaml --machine pump --manifest ml/data/interim/splits-local.csv
# Attempt 2 (current) uses ml/configs/ae_wide_gpu.yaml. Re-score a finished run per ID/split:
uv run pulsecheck-evaluate ml/artifacts/runs/<run-dir> --manifest ml/data/interim/splits-local.csv
```

The committed `ml/data/manifests/mimii.csv` and `splits.csv` are the 4,640-clip
research manifests, which also include `id_04`. Finished runs are pinned to manifest
hashes, so keep them. The manifest and split commands refuse to replace an existing
file unless you pass `--force`. Training configs use the committed `splits.csv`, which
needs the `id_04` audio, so pass `--manifest` for the three-ID download above.

Training never touches end-user devices. Phones and laptops only record and
upload WAV clips; scoring runs on the server with a ~1,000-parameter model that
is cheap even on CPU-only hosts.

`make train` runs both model families with `ml/configs/baseline_ae.yaml`. It never
downloads audio implicitly. Run from the repository root. Artifacts include best
weights, feature configuration, training-only normalization, TensorBoard logs,
per-recording scores, grouped metrics and score histograms in ignored
`ml/artifacts/runs/`. These research artifacts are not deployable model cards.

The downloader verifies official license metadata, sizes and published checksums,
refuses ZIP traversal and overwrites, and requires estimated free disk space.
An interrupted extraction must be inspected before retrying; no destructive
automatic cleanup is performed. Preserve the raw data and provenance together.

Held-out machine IDs never appear in training or validation. The separate
`test_seen` protocol measures new recordings from known units; report it separately
from `test_unseen`. A shared source hash cannot appear twice in the manifest.
See [ADR 0009](docs/adr/0009-splits.md) for this explicit distinction.

## Layout and audit trail

- `packages/pulsecheck-dsp`: shared WAV, resampling, normalization, Mel, patch and quality code.
- `ml`: data preparation, CPU/GPU autoencoder training and per-ID evaluation (`pulsecheck-evaluate`); export still pending.
- `backend`: local V4 API, SQLite history and reviewed manual matching.
- `frontend`: TypeScript scaffold and dependency-free V4 recording UI in `v4/`.
- `docs/adr`: architectural decisions, including pending implementation details.
- `docs/phases`: phase plans, reports and acceptance evidence.
- `docs/verification`: milestone command outputs and JSONL exit-code records, written
  with `tasks.py check --record`. Routine runs log to ignored `.cache/verification`.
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
and local tools out of Git. CI runs lint, types, unit tests and a browser smoke test
with synthetic audio. The manual E2E workflow fails explicitly until the real
end-to-end suite is implemented.

Code is [MIT licensed](LICENSE). Dataset licensing is checked at download
time; the code license does not relicense data or establish weight redistribution
rights.

## Local research queue on Windows

Start Ollama locally with the default loopback address. Install uv and the NVIDIA
driver first. From the repository root, run setup once with the worker stopped.
It syncs the cu128 workspace, downloads both models, builds the alias, and benchmarks.
The process-only policy option allows this local script without changing Windows defaults.

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File scripts/setup-local-ai.ps1
uv run python scripts/tasks.py local-ai
```

The second command alone starts the foreground overnight worker. Keep Windows awake.
Submit work from another terminal. Stop with Ctrl+C. Use UTF-8 for model output.

```powershell
uv run python -m local_ai dsp "Explain how to verify a 440 Hz spectral peak."
uv run python -m local_ai fft 42
uv run python -X utf8 -m local_ai status
```

The 12 role names are acquisition, enrollment, learned-distances, domain-change,
microphone, states, dsp, calibration, validation, customer-ui, documentation-retrieval
and browser. Each supplies a role to one local model. Include the relevant observations
in your prompt. Ctrl+C starts no new jobs, then waits for running ones and saves their
results. A training job can keep the worker open until it ends. No repository access, arbitrary commands or automatic cloud calls
are granted to the model. Reserve architecture, difficult math and final review for Codex.

Only fixed Python jobs execute. The fft job takes a nonnegative seed. The train job
takes fan or pump and invokes the existing baseline CUDA pipeline with its configured
manifest. Check the data gate before scheduling training. Run GPU workloads through
this queue because independently started processes do not honor its lock.
Use a dedicated local Ollama service with no competing clients.

Run `uv run python -m local_ai drain` for a single pass or
`uv run python -m local_ai benchmark` to repeat the synthetic benchmark with the worker
stopped. Results and prompts are plaintext in ignored `.local-ai/queue.sqlite`.
Back up that directory, including runs and benchmark logs. Interrupted jobs restart
on the next launch, up to three attempts. Failed jobs remain visible in status.
Resubmit them after resolving the cause. See the [benchmark and limits](docs/phases/local-ai-report.md).
