# PulseCheck — AI Agent Build Prompt

> **How to use this file:** Paste this whole document into your coding agent (Claude Code, Cursor, etc.) as the system/task prompt, or save it in the repo root as `AGENT.md` / `CLAUDE.md` so the agent re-reads it every session. Fill in the `[[USER INPUT]]` blocks in Section 0 before starting.

---

## 0. User Inputs (fill these in before running the agent)

```
[[USER INPUT]]
PROJECT_NAME:        PulseCheck            # or SonicRig
REPO_LICENSE:        MIT                   # code license; datasets keep their own licenses
GPU_AVAILABLE:       yes / no              # affects training config defaults
TARGET_HOST:         local docker / home server / cloud VM
PRIMARY_DEVICES:     phone (iOS/Android) + laptop
STARTER_MACHINES:    fan, pump             # MIMII machine types for Phase 1
COMMERCIAL_USE:      no                    # if yes, MIMII DUE (NC license) cannot be used for shipped weights
```

---

## 1. Your Role and Mission

You are a senior full-stack ML engineer building **PulseCheck**, a self-hostable **Acoustic & Vibration Diagnostic Helper** for home appliances, small workshops, and makers. Users register a machine, record healthy baselines with their phone or laptop, then record later clips. The system returns an anomaly score, a health status, the time and frequency regions that drove the score, and a plain-language physical inspection checklist.

You will build it in **five gated phases**. You must not start a phase until the previous phase's acceptance gate passes and you have written its phase report.

### 1.1 Non-negotiable principles

1. **One preprocessing implementation.** Audio loading, resampling, normalization, and log-Mel generation live in exactly one shared Python package (`packages/pulsecheck-dsp`). Training and the backend both import it. Never re-implement feature extraction in two places.
2. **No leakage.** Splits are by machine ID and by source file. Windows from one recording never appear in two splits.
3. **Bad recordings never produce fault alerts.** Signal-quality checks run before inference. A failed quality check returns `status: "recording_rejected"` with a reason, not an anomaly score.
4. **Honesty over impressiveness.** Report real metrics, including failures under domain shift. Never claim the app detects a specific fault; it flags deviation from that asset's normal and suggests what to inspect.
5. **Not a safety device.** The UI and README state plainly that PulseCheck does not replace professional inspection, and that anything involving gas, high voltage, or pressurized systems should be checked by a qualified person.
6. **Record every decision.** Every architectural choice gets an ADR in `docs/adr/` (format in Section 9).
7. **Datasets are never committed.** They are downloaded by script into gitignored folders. Licenses are documented in `docs/datasets.md`.

### 1.2 Agent working protocol

- Work phase by phase. At the start of each phase, write a short plan in `docs/phases/phase-N-plan.md`. At the end, write `docs/phases/phase-N-report.md` with what was built, metrics, known issues, and gate results.
- Commit in small, logically scoped commits using Conventional Commits (`feat(ml): ...`, `fix(api): ...`).
- Run linters and tests before every commit.
- **Stop and ask the user** when: a dataset download exceeds ~5 GB, a license is unclear, a decision would change the public API after Phase 3, a metric gate fails twice, or you'd need to add a paid service.

---

## 2. Technology Stack — Every Product, Its Job, and Why

Each entry lists **what it is**, **its job in PulseCheck**, **why it was chosen**, and **rejected alternatives**. Pin versions in lockfiles; the versions below are minimums.

### 2.1 Languages and tooling

| Product | Job in PulseCheck | Why | Rejected alternatives |
|---|---|---|---|
| **Python 3.11+** | ML, DSP, backend | Mature audio/ML ecosystem; 3.11 is fast and well supported by PyTorch and ONNX Runtime | 3.12+ only if all wheels confirmed available |
| **uv** | Python package and workspace manager | One tool for venvs, lockfiles, and a monorepo workspace linking `ml`, `backend`, and `pulsecheck-dsp`; very fast installs in Docker | Poetry (slower, weaker workspace support), pip-tools |
| **TypeScript 5** | Frontend | Type safety across the API boundary via generated types | Plain JS |
| **pnpm** | Node package manager | Fast, strict dependency resolution | npm, yarn |
| **Ruff** | Python lint and format | Replaces flake8 + isort + black in one fast tool | black + flake8 |
| **mypy (strict on `pulsecheck-dsp` and `backend/app`)** | Static typing | Catches shape and None bugs in the DSP and API layers | pyright (acceptable substitute) |
| **ESLint + Prettier** | Frontend lint and format | Standard | Biome (acceptable substitute) |
| **pre-commit** | Runs linters on commit | Keeps the repo clean for contributors | Husky only |
| **Make** | Task runner (`make dev`, `make test`, `make train`) | Universally available, readable entry points | just, npm scripts |

### 2.2 Signal processing and machine learning (Phases 1–2)

| Product | Job | Why | Notes / alternatives |
|---|---|---|---|
| **PyTorch 2.x** | Model definition and training | Standard research framework, clean ONNX export | TensorFlow (rejected: weaker export story for this stack) |
| **torchaudio** | Resampling and Mel filterbanks inside training | GPU-accelerated, matches PyTorch tensors | |
| **soundfile (libsndfile)** | Reading and writing WAV | Reliable, fast, no ffmpeg needed for WAV | librosa.load (slower, hides resampling) |
| **soxr (python-soxr)** | High-quality resampling in `pulsecheck-dsp` | Deterministic, high-quality, identical results in training and inference | `scipy.signal.resample_poly` as fallback |
| **NumPy / SciPy** | Array math, filtering, signal stats | Foundational | |
| **librosa** | Reference implementation for testing Mel parity only | Used in tests to cross-check our Mel output | Not used in the runtime path |
| **scikit-learn** | ROC-AUC, pAUC, PR-AUC, threshold utilities | Correct, well-tested metric implementations | |
| **Pydantic + YAML configs** | Experiment configuration (`ml/configs/*.yaml`) | Typed, validated configs; same library as backend | Hydra (rejected: heavier than needed) |
| **TensorBoard** | Training curves | Free, local, no account | MLflow / W&B (optional later, not default) |
| **ONNX + onnxruntime** | Export and CPU inference | Small runtime image, no PyTorch in production backend, fast CPU inference | TorchScript (acceptable fallback if export fails) |
| **matplotlib** | Evaluation report figures | Static figures in phase reports | |

### 2.3 Backend (Phase 3)

| Product | Job | Why | Alternatives |
|---|---|---|---|
| **FastAPI** | HTTP API | Async, automatic OpenAPI schema (used to generate frontend types), Pydantic validation | Flask, Django REST |
| **Uvicorn** | ASGI server | Standard FastAPI server | Gunicorn + Uvicorn workers in production |
| **Pydantic v2 + pydantic-settings** | Request/response schemas and environment config | Strict validation, settings from `.env` | |
| **SQLAlchemy 2.0 (async)** | ORM and query layer | Mature, typed 2.0 API | SQLModel (rejected: thinner, less control) |
| **asyncpg** | PostgreSQL async driver | Fastest Postgres driver for async SQLAlchemy | psycopg 3 |
| **Alembic** | Database migrations | Versioned, reviewable schema changes; tested in CI | |
| **PostgreSQL 16** | Primary data store | Reliable, JSONB for band summaries and model metadata, good for time-series trend queries at this scale | SQLite (rejected for multi-user self-host), TimescaleDB (unneeded at this scale) |
| **Local filesystem storage behind a `StorageBackend` interface** | Stores uploaded WAVs and derived arrays | Zero extra services for self-hosters; interface allows S3/MinIO later | MinIO by default (rejected: extra container for little benefit at v1) |
| **python-multipart** | Multipart upload parsing | Required by FastAPI for file uploads | |
| **structlog** | Structured JSON logging | Searchable logs with request IDs | stdlib logging alone |

**Inference execution decision:** Clips are ≤ 10 s and the ONNX model runs on CPU in well under a second, so inference runs **synchronously inside the request** via `run_in_threadpool`. No Celery/Redis in v1. Write an ADR documenting this and the trigger for revisiting it (e.g., p95 latency > 3 s or batch re-scoring features).

### 2.4 Frontend (Phase 4)

| Product | Job | Why | Alternatives |
|---|---|---|---|
| **Next.js 14+ (App Router)** | Frontend framework | File-based routing, good mobile performance, can run as a standalone Node server in Docker | Vite + React SPA (acceptable; Next chosen for routing and SSR of asset pages) |
| **React 18** | UI library | Standard | |
| **Tailwind CSS** | Styling | Fast, consistent, mobile-first | CSS modules |
| **shadcn/ui (Radix primitives)** | Accessible UI components | Copy-in components, no heavy dependency, accessible by default | MUI (heavier) |
| **TanStack Query** | Server-state fetching and caching | Handles loading/error/retry and cache invalidation after a new scan | SWR |
| **Zustand** | Small client state (recorder state machine) | Minimal API | Redux (overkill) |
| **Zod** | Runtime validation of form inputs | Pairs with TypeScript | |
| **openapi-typescript + openapi-fetch** | Generated API types and client from FastAPI's OpenAPI | One source of truth for the API contract | Hand-written types (rejected: drift) |
| **Recharts** | Health trendlines on asset cards | Simple, responsive | Chart.js |
| **HTML Canvas (custom component)** | Spectrogram and anomaly heatmap rendering | Fast rendering of 2D arrays; full control over colormap | Plotly (heavy) |
| **Web Audio API — `getUserMedia` + `AudioWorklet`** | Raw PCM microphone capture | Captures uncompressed audio; see browser decisions below | MediaRecorder (rejected for model input) |
| **Web Audio `AnalyserNode`** | Live waveform and live spectrogram preview while recording | Real-time preview only; never used as model input | |
| **DeviceMotion API** | Optional 3-axis accelerometer capture | Only browser path to phone motion sensors | |

**Critical browser capture decisions (write an ADR):**

- Request the microphone with `echoCancellation: false`, `noiseSuppression: false`, `autoGainControl: false`. Browser voice processing removes exactly the steady machine tones we need to analyze.
- Capture raw Float32 PCM in an `AudioWorklet`, encode to 16-bit PCM WAV on the client, upload the WAV. Do **not** upload MediaRecorder Opus/AAC — lossy codecs distort high-frequency content.
- Record at the device's native rate (usually 44.1 or 48 kHz) and include it in the WAV header. The **backend** resamples to 16 kHz using `pulsecheck-dsp`, so resampling is identical to training.
- Both microphone and DeviceMotion require a **secure context (HTTPS or localhost)**. iOS Safari also requires `DeviceMotionEvent.requestPermission()` triggered from a user tap. Document how self-hosters get HTTPS on a LAN (e.g., Caddy with a local CA or a tunnel) in the README.
- Be honest about accelerometer limits: browsers typically deliver motion events at roughly 60–100 Hz, so motion data supports only coarse vibration intensity and low-frequency patterns, not bearing or gear frequencies. The UI labels it "coarse vibration" and it never drives the anomaly score in v1; it is stored and summarized (RMS per axis, dominant low frequency) for trend context.

### 2.5 Testing

| Product | Job |
|---|---|
| **pytest + pytest-asyncio** | Python unit and integration tests |
| **hypothesis** | Property tests for DSP (e.g., normalization never produces NaN, any length input yields valid windows) |
| **httpx (AsyncClient)** | API endpoint tests |
| **testcontainers-python** | Real PostgreSQL in integration tests and migration tests |
| **Vitest + React Testing Library** | Frontend unit and component tests |
| **Playwright** | End-to-end tests with a fake microphone (`--use-fake-device-for-media-stream` and `--use-file-for-fake-audio-capture` pointing at a sample WAV) |

### 2.6 Packaging, CI, and release

| Product | Job |
|---|---|
| **Docker (multi-stage builds)** | Small runtime images: backend image contains onnxruntime, not PyTorch |
| **Docker Compose** | Runs `frontend`, `backend`, `db` (and an optional `caddy` profile for HTTPS) |
| **GitHub Actions** | Lint, type-check, test (Python + TS), build images, run Playwright on PRs |
| **Mermaid** | Architecture diagrams in `docs/` that render on GitHub |

---

## 3. System Architecture

### 3.1 High-level component diagram

```mermaid
flowchart LR
  subgraph Browser["Browser (phone / laptop)"]
    UI[Next.js UI]
    REC[AudioWorklet recorder<br/>WAV encoder]
    MOT[DeviceMotion capture]
    PREV[AnalyserNode live preview]
  end

  subgraph Backend["FastAPI backend"]
    API[API routes /api/v1]
    QC[Quality checks]
    DSP[pulsecheck-dsp<br/>resample · normalize · log-Mel]
    INF[ONNX Runtime inference]
    SCORE[Scoring & calibration]
    CHK[Checklist rule engine]
    STORE[StorageBackend]
  end

  DB[(PostgreSQL)]
  FS[(Audio volume)]
  REG[(Model registry dir<br/>*.onnx + model_card.json)]

  UI --> REC & MOT & PREV
  REC -- multipart WAV + motion JSON --> API
  API --> STORE --> FS
  API --> QC --> DSP --> INF --> SCORE --> CHK
  INF --- REG
  API <--> DB
  CHK --> API --> UI
```

### 3.2 Offline training pipeline (Phases 1–2)

```mermaid
flowchart LR
  A[download_datasets.sh] --> B[raw/ WAVs]
  B --> C[manifest.py<br/>file · machine_type · machine_id · label · domain · snr]
  C --> D[splits.py<br/>split by machine_id + file]
  D --> E[pulsecheck-dsp features]
  E --> F[train.py<br/>Conv Autoencoder on normal only]
  F --> G[evaluate.py<br/>ROC-AUC · pAUC · PR-AUC<br/>per machine type / ID / domain]
  G --> H[export/to_onnx.py]
  H --> I[parity.py<br/>PyTorch vs ONNX]
  I --> J[backend/model_registry/]
```

### 3.3 Diagnostic request lifecycle

```mermaid
sequenceDiagram
  participant U as User
  participant FE as Frontend
  participant API as FastAPI
  participant DB as PostgreSQL
  U->>FE: Tap "Run Diagnostic", follow positioning guide
  FE->>FE: Record 10 s raw PCM (+ motion if allowed)
  FE->>API: POST /assets/{id}/recordings (WAV, motion.json, mic_position, notes)
  API->>API: Save file, quality checks
  alt quality fails
    API-->>FE: 201 recording + quality.passed=false + reasons
    FE-->>U: "Re-record: too quiet / clipped / noisy" with tips
  else quality passes
    FE->>API: POST /recordings/{id}/diagnose
    API->>API: resample → log-Mel → ONNX → per-frame & per-band error
    API->>DB: load asset baseline stats
    API->>API: z-score → 0–100 score → status → checklist
    API->>DB: insert diagnostic_run
    API-->>FE: score, status, highlights, spectrogram preview, checklist
    FE-->>U: Results page
  end
  U->>FE: Mark "real issue" / "false alarm", log maintenance
  FE->>API: POST /diagnostic-runs/{id}/feedback
```

---

## 4. Folder Structure (Monorepo) — Labeled

Every folder below has a single responsibility. The labels in `#` comments are part of the spec; reproduce this layout exactly, then add files as needed inside it.

```
pulsecheck/
├── AGENT.md                          # This prompt — agent re-reads every session
├── README.md                         # Quickstart, screenshots, limitations, HTTPS guide, attribution
├── LICENSE                           # Code license (datasets have their own)
├── Makefile                          # make dev | test | lint | train | export | seed-demo
├── docker-compose.yml                # Production-style: frontend, backend, db
├── docker-compose.dev.yml            # Dev overrides: hot reload, mounted source
├── .env.example                      # Every env var, documented, safe defaults
├── pyproject.toml                    # uv workspace root (members: packages/*, ml, backend)
├── uv.lock
├── .pre-commit-config.yaml
├── .github/
│   └── workflows/
│       ├── ci.yml                    # Lint, typecheck, unit + integration tests, migrations test
│       └── e2e.yml                   # Playwright against docker compose
│
├── docs/                             # ── DOCUMENTATION ──
│   ├── architecture.md               # Diagrams from Section 3, kept current
│   ├── api.md                        # Endpoint overview (OpenAPI is the source of truth)
│   ├── datasets.md                   # Sources, licenses, citation text, what may be redistributed
│   ├── model_card.md                 # Training data, metrics, known failure modes
│   ├── limitations.md                # What the app cannot do; safety disclaimer
│   ├── adr/                          # Architecture Decision Records 0001-*.md …
│   └── phases/                       # phase-N-plan.md and phase-N-report.md
│
├── packages/
│   └── pulsecheck-dsp/               # ── SHARED SIGNAL PROCESSING (single source of truth) ──
│       ├── pyproject.toml
│       ├── src/pulsecheck_dsp/
│       │   ├── config.py             # FeatureConfig: sr, n_fft, hop, n_mels, fmin, fmax, window_s
│       │   ├── io.py                 # load_wav() → float32 mono, original sr
│       │   ├── resample.py           # to_target_sr() via soxr
│       │   ├── normalize.py          # fixed-reference gain, DC removal; no per-clip peak norm
│       │   ├── melspec.py            # log_mel() numpy implementation (+ torch twin, parity-tested)
│       │   ├── windows.py            # frame/patch slicing with fixed hop
│       │   ├── quality.py            # clipping, RMS dBFS, silence ratio, SNR estimate, duration
│       │   └── bands.py              # band definitions + per-band error aggregation
│       └── tests/                    # unit + hypothesis property tests + librosa parity test
│
├── ml/                               # ── RESEARCH & TRAINING (never in runtime image) ──
│   ├── pyproject.toml
│   ├── configs/
│   │   ├── features.yaml             # Mirrors FeatureConfig; copied into model_card.json on export
│   │   ├── baseline_ae.yaml          # Phase 1 model + training hyperparameters
│   │   ├── augment.yaml              # Phase 2 augmentation settings
│   │   └── eval_domain_shift.yaml    # Phase 2 evaluation matrix
│   ├── data/                         # GITIGNORED
│   │   ├── raw/                      # Untouched downloads, one folder per dataset
│   │   ├── interim/                  # Resampled/standardized WAVs (optional cache)
│   │   ├── processed/                # Cached log-Mel arrays (.npy) keyed by config hash
│   │   ├── noise/                    # Background noise clips for augmentation
│   │   └── manifests/                # CSV manifests + split files (these small CSVs ARE committed)
│   ├── src/pulsecheck_ml/
│   │   ├── data/
│   │   │   ├── download.py           # Fetch datasets, verify checksums, print license notice
│   │   │   ├── manifest.py           # Build manifest from folder naming conventions
│   │   │   ├── splits.py             # Leakage-safe splits by machine_id + file; asserts no overlap
│   │   │   └── dataset.py            # PyTorch Dataset returning log-Mel patches
│   │   ├── augment/                  # time/freq masking, noise mixing, gain, mild time-stretch
│   │   ├── models/
│   │   │   ├── conv_ae.py            # Phase 1 convolutional autoencoder
│   │   │   └── registry.py           # name → model class
│   │   ├── training/
│   │   │   ├── train.py              # CLI: uv run train --config configs/baseline_ae.yaml
│   │   │   └── loop.py               # Train/val loop, early stopping, checkpointing, seeding
│   │   ├── evaluation/
│   │   │   ├── metrics.py            # ROC-AUC, pAUC(0.1), PR-AUC, per-group breakdowns
│   │   │   ├── domain_shift.py       # Source vs target, SNR sweeps, speed sweeps
│   │   │   └── report.py             # Writes markdown + figures into artifacts/runs/<id>/
│   │   └── export/
│   │       ├── to_onnx.py            # Export + write model_card.json
│   │       └── parity.py             # Max abs diff PyTorch vs ONNX on fixed test set
│   ├── notebooks/                    # Exploration only; nothing imported from here
│   ├── artifacts/                    # GITIGNORED — runs/<timestamp>_<config_hash>/
│   └── tests/
│
├── backend/                          # ── RUNTIME API SERVICE ──
│   ├── pyproject.toml
│   ├── Dockerfile                    # Multi-stage; onnxruntime only, no torch
│   ├── alembic.ini
│   ├── alembic/versions/             # Migrations, one per schema change
│   ├── model_registry/               # Mounted volume: <model_name>/<version>/model.onnx + model_card.json
│   ├── app/
│   │   ├── main.py                   # App factory, router mounting, CORS, lifespan (load models once)
│   │   ├── core/
│   │   │   ├── config.py             # Settings (pydantic-settings) from env
│   │   │   ├── logging.py            # structlog setup, request IDs
│   │   │   └── errors.py             # Typed exceptions → consistent JSON error bodies
│   │   ├── db/
│   │   │   ├── base.py               # Declarative base, naming conventions
│   │   │   └── session.py            # Async engine + session dependency
│   │   ├── models/                   # SQLAlchemy ORM: asset, recording, baseline, diagnostic_run,
│   │   │                             #   maintenance_log, feedback
│   │   ├── schemas/                  # Pydantic request/response models (API contract)
│   │   ├── repositories/             # DB access only; no business logic
│   │   ├── services/
│   │   │   ├── storage.py            # StorageBackend interface + LocalStorage
│   │   │   ├── quality.py            # Wraps pulsecheck_dsp.quality with thresholds from config
│   │   │   ├── inference.py          # ModelRegistry, ONNX session, category → model mapping
│   │   │   ├── scoring.py            # Raw error → z → 0–100 → status; highlights extraction
│   │   │   ├── calibration.py        # Baseline stats per asset; threshold tuning from feedback
│   │   │   ├── checklist.py          # Rule engine: (category, band, temporal pattern) → items
│   │   │   └── motion.py             # Accelerometer summary (RMS per axis, dominant low freq)
│   │   ├── rules/checklists/         # YAML rule files per machine category + generic.yaml
│   │   └── api/v1/routes/
│   │       ├── health.py             # GET /health, GET /models
│   │       ├── assets.py
│   │       ├── recordings.py
│   │       ├── baselines.py
│   │       ├── diagnostics.py
│   │       └── feedback.py           # feedback + maintenance logs
│   └── tests/
│       ├── unit/                     # scoring, checklist rules, quality thresholds
│       ├── integration/              # API + real Postgres via testcontainers
│       └── fixtures/                 # Tiny WAVs: normal, clipped, silent, noisy
│
├── frontend/                         # ── WEB UI ──
│   ├── package.json
│   ├── Dockerfile                    # Next.js standalone output
│   ├── next.config.ts
│   ├── public/
│   │   └── worklets/recorder-processor.js   # AudioWorklet (must be served as static file)
│   ├── src/
│   │   ├── app/                      # Routes (App Router)
│   │   │   ├── page.tsx              # Dashboard: asset cards
│   │   │   ├── assets/new/page.tsx   # Register asset
│   │   │   ├── assets/[assetId]/page.tsx            # Asset detail: trend, history, baselines
│   │   │   ├── assets/[assetId]/baseline/page.tsx   # Guided baseline capture (3–5 clips)
│   │   │   ├── assets/[assetId]/record/page.tsx     # Guided diagnostic capture
│   │   │   └── runs/[runId]/page.tsx                # Results: score, spectrogram, checklist, feedback
│   │   ├── components/
│   │   │   ├── ui/                   # shadcn/ui primitives
│   │   │   ├── assets/               # AssetCard, HealthBadge, TrendSparkline
│   │   │   ├── recorder/             # RecorderPanel, LevelMeter, PositionGuide, CountdownTimer
│   │   │   ├── spectrogram/          # SpectrogramCanvas, AnomalyOverlay, LivePreview
│   │   │   ├── results/              # ScoreGauge, HighlightList, PlainLanguageSummary
│   │   │   └── checklist/            # InspectionChecklist, FeedbackDialog, MaintenanceLogForm
│   │   ├── lib/
│   │   │   ├── api/                  # generated schema.d.ts + typed client wrapper
│   │   │   ├── audio/                # recorder state machine, wav-encoder.ts, level metering
│   │   │   ├── motion/               # DeviceMotion permission + sampling
│   │   │   └── format/               # Score/status text, band names in plain language
│   │   └── stores/                   # Zustand stores (recorder)
│   └── tests/
│       ├── unit/                     # Vitest: wav encoder, formatters, components
│       └── e2e/                      # Playwright with fake mic
│
├── samples/                          # Small demo WAVs (only redistributable sources; see datasets.md)
└── scripts/
    ├── download_datasets.sh          # Calls ml/src/pulsecheck_ml/data/download.py
    ├── seed_demo.py                  # Creates demo assets, baselines, and runs from samples/
    └── gen_api_types.sh              # FastAPI OpenAPI → frontend/src/lib/api/schema.d.ts
```

**Dependency direction rule (enforce it):** `frontend → (HTTP) → backend → pulsecheck-dsp`; `ml → pulsecheck-dsp`. `backend` never imports `ml`. `pulsecheck-dsp` imports nothing from the project. Inside the backend: `routes → services → repositories → models`; routes contain no business logic.

---

## 5. Data Model (PostgreSQL)

Use UUID primary keys, `created_at`/`updated_at` timestamps (UTC), and Alembic for every change.

**assets**
- `id`, `name`, `category` (enum: `fan`, `pump`, `valve`, `slide_rail`, `gearbox`, `compressor`, `appliance`, `power_tool`, `other`), `model_category` (which trained model family serves it), `location`, `operating_notes`, `default_mic_position`, `watch_z` (float, default 2.0), `anomaly_z` (float, default 3.0), `archived` (bool)

**recordings**
- `id`, `asset_id` FK, `kind` (`baseline` | `diagnostic`), `file_path`, `original_sample_rate`, `duration_s`, `channels`, `mic_position` (free text + enum hint: `near_intake`, `near_exhaust`, `motor_housing`, `on_mount`, `other`), `operating_mode`, `device_info` (JSONB: user agent, mic label), `quality` (JSONB: `rms_dbfs`, `peak_dbfs`, `clipping_ratio`, `silence_ratio`, `snr_estimate_db`, `passed`, `reasons[]`), `motion_summary` (JSONB, nullable), `notes`

**baselines**
- `id`, `asset_id` FK, `model_name`, `model_version`, `recording_ids` (UUID[]), `error_mean`, `error_std`, `band_error_mean` (JSONB), `band_error_std` (JSONB), `is_active` (bool; one active per asset per model version)

**diagnostic_runs**
- `id`, `recording_id` FK, `asset_id` FK, `baseline_id` FK nullable, `model_name`, `model_version`, `raw_error`, `z_score`, `anomaly_score` (0–100), `status` (`normal` | `watch` | `anomaly` | `uncalibrated` | `recording_rejected`), `band_summary` (JSONB: per-band z), `time_highlights` (JSONB: list of `{start_s, end_s, z}`), `temporal_pattern` (`steady` | `periodic_bursts` | `transient` | `intermittent`), `checklist` (JSONB snapshot of items shown), `spectrogram_preview_path`

**user_feedback**
- `id`, `diagnostic_run_id` FK, `verdict` (`real_issue` | `false_alarm` | `unsure`), `false_alarm_reason` (`background_noise` | `different_mic_position` | `different_operating_mode` | `other`), `comment`

**maintenance_logs**
- `id`, `asset_id` FK, `diagnostic_run_id` FK nullable, `action` (text), `checklist_items_done` (JSONB), `performed_at`, `follow_up_recording_id` FK nullable

Indexes: `diagnostic_runs (asset_id, created_at DESC)` for trends; `recordings (asset_id, kind)`.

---

## 6. API Contract (`/api/v1`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness + DB check |
| GET | `/models` | Loaded models, versions, supported categories |
| POST | `/assets` | Create asset |
| GET | `/assets` | List with last score/status (for cards) |
| GET | `/assets/{id}` | Detail |
| PATCH | `/assets/{id}` | Update (incl. thresholds) |
| DELETE | `/assets/{id}` | Archive (soft delete) |
| POST | `/assets/{id}/recordings` | Multipart upload: `audio` (WAV), optional `motion` (JSON), `kind`, `mic_position`, `operating_mode`, `notes`. Runs quality checks; returns recording + quality |
| GET | `/recordings/{id}/audio` | Stream the WAV back for playback |
| POST | `/assets/{id}/baselines` | Build baseline from ≥3 passing `baseline` recordings |
| GET | `/assets/{id}/baselines` | List baselines |
| POST | `/recordings/{id}/diagnose` | Run inference; returns `DiagnosticResult` |
| GET | `/assets/{id}/diagnostic-runs?limit=&before=` | History for trend chart |
| GET | `/diagnostic-runs/{id}` | Full result incl. spectrogram preview |
| POST | `/diagnostic-runs/{id}/feedback` | Verdict + reason |
| POST | `/assets/{id}/maintenance-logs` | Log action |
| GET | `/assets/{id}/maintenance-logs` | List |

**`DiagnosticResult` shape:**
```json
{
  "run_id": "uuid",
  "status": "watch",
  "anomaly_score": 71,
  "z_score": 2.4,
  "calibrated": true,
  "model": {"name": "conv_ae_fan", "version": "1.0.0"},
  "summary": "The sound differed from this fan's normal mostly in the low range, in repeating bursts.",
  "band_summary": [{"band": "low", "range_hz": [20, 500], "z": 2.9}, ...],
  "time_highlights": [{"start_s": 3.2, "end_s": 4.1, "z": 3.6}],
  "temporal_pattern": "periodic_bursts",
  "spectrogram": {"n_mels": 64, "n_frames": 313, "hop_s": 0.032, "db_min": -80, "db_max": 0,
                  "values_b64_uint8": "...", "error_b64_uint8": "..."},
  "checklist": [{"id": "fan.mounting_bolts", "text": "Check mounting bolts and the fan housing for looseness.", "why": "Repeating low-frequency bursts often come from loose mounts or imbalance."}],
  "disclaimer": "PulseCheck flags changes from this machine's normal sound. It is not a safety inspection."
}
```

Errors use one shape: `{"error": {"code": "QUALITY_REJECTED", "message": "...", "details": {...}}}`. After running `scripts/gen_api_types.sh`, the frontend must compile against the generated types; CI fails if types are stale.

---

## 7. How the Application Works (Behavioral Spec)

### 7.1 Asset registration and baselines
1. User creates an asset, picks a category, describes operating mode and where they'll hold the mic.
2. The app maps the category to a model family: `fan → conv_ae_fan`, `pump → conv_ae_pump`, `valve → conv_ae_valve`, etc. Categories with no dedicated model (`compressor`, `appliance`, `power_tool`, `other`) use `conv_ae_generic` (trained on all machine types) and the UI shows "general model — results are less specific."
3. Guided baseline capture: 3–5 clips of 10 s each, same position and mode, with a reminder to record when the machine is known to be healthy. Each clip must pass quality checks.
4. Backend scores each baseline clip, stores mean and standard deviation of reconstruction error (overall and per band) as the asset's active baseline. If the baseline clips themselves vary wildly (coefficient of variation above a configured limit), warn the user to re-record more consistently.

### 7.2 Recording quality gate (runs on every upload)
Thresholds live in config and are documented in `docs/limitations.md`. Starting values (tune in Phase 2 and record in an ADR):
- Duration < 5 s → reject.
- Clipping: > 0.1% of samples with |x| ≥ 0.999 → reject ("move the phone farther away").
- Too quiet: RMS below about −55 dBFS → reject ("move closer").
- Mostly silent: > 50% of frames below the noise floor → reject ("is the machine running?").
- High ambient noise / low SNR estimate → accept with warning; diagnostic result is labeled lower confidence.

The frontend also shows a live level meter during recording and warns before upload when the level is clearly too low or clipping.

### 7.3 Scoring
1. Resample to 16 kHz mono → fixed-reference normalization (no per-clip peak normalization: it amplifies silence and hides loudness changes) → log-Mel → patch windows → ONNX autoencoder → reconstruction error per patch.
2. Aggregate: overall error (mean over patches), per-frame error (time highlights), per-Mel-band error grouped into bands. With 16 kHz audio the usable range is up to 8 kHz. Default bands: **low 20–500 Hz**, **mid 500–2000 Hz**, **high 2000–8000 Hz**.
3. Calibrated path (active baseline exists): `z = (error − baseline_mean) / baseline_std` (floor `std` to avoid division by tiny values). Score maps z to 0–100 with a smooth monotonic function so that z ≈ watch threshold lands around 60 and z ≈ anomaly threshold lands around 80; document the exact formula in an ADR. Status: `normal` below `watch_z`, `watch` between, `anomaly` at or above `anomaly_z`.
4. Uncalibrated path (no baseline): use the model family's training-set normal distribution from `model_card.json`, set `status: "uncalibrated"`, and tell the user to record baselines for meaningful results.
5. Temporal pattern classifier (rule-based, on the per-frame error curve): `steady` (elevated throughout), `periodic_bursts` (autocorrelation peak of the error curve), `transient` (one short spike), `intermittent` (irregular spikes).

### 7.4 Inspection checklist engine
YAML rules in `backend/app/rules/checklists/`, one file per category plus `generic.yaml`. Each rule matches on `band` (which band has the highest z above threshold), `temporal_pattern`, and optionally `status`, and yields items with `text` and `why`. The domain knowledge to encode:
- Low band + periodic bursts → looseness, imbalance, mounting bolts, belt slap, cyclic valve or piston events.
- Mid/high band + steady broadband → friction, air or fluid leaks, bearing or gear wear, worn brushes.
- Transient → something struck or rubbed once; check for debris or loose parts.
- Always include process items: re-record from the same position to confirm, compare near intake vs exhaust, log a follow-up scan after any adjustment.

Rules must never name a definitive fault. Phrase them as "check" and "inspect." Unit-test every rule file for schema validity and that every category falls back to `generic.yaml`.

### 7.5 Feedback and threshold tuning
- Each result offers "Real issue", "False alarm" (with reason), or "Not sure."
- Threshold suggestions: after ≥ 3 false-alarm verdicts on an asset, compute a suggested `watch_z` just above the false-alarm z-scores (capped at a configured maximum, e.g., 4.0). Show the suggestion to the user with the reason; **never change thresholds silently.**
- False alarms tagged `different_mic_position` or `different_operating_mode` trigger a prompt to record an additional baseline for that setup instead of raising thresholds.
- History timeline on the asset page combines runs, feedback, and maintenance logs in one chronological list.

---

## 8. Build Phases with Acceptance Gates

### Phase 0 — Scaffold (short)
- Create the folder structure in Section 4, uv workspace, pnpm project, pre-commit, Makefile, CI skeleton, empty Compose file, ADR template, and ADRs 0001–0005 for the stack decisions in Section 2.
- **Gate:** `make lint` and `make test` pass on an empty-but-wired repo; CI green.

### Phase 1 — Data pipeline, spectrograms, baseline model
1. `download.py` fetches a starter slice of **MIMII** (`STARTER_MACHINES`, one SNR level first, e.g. 6 dB) and optionally **ToyADMOS2**. Verify checksums where published. Print the license on download.
2. `manifest.py` parses dataset folder conventions into a manifest CSV: `path, dataset, machine_type, machine_id, label, domain, snr_db, duration_s, sr`.
3. `splits.py`: train = normal clips only; validation = held-out normal clips for early stopping; test = held-out normals + all anomalies. Split by file; also produce a **held-out machine ID** test set to measure generalization to unseen units. Assert zero file overlap between splits in a test.
4. Feature config (starting point, record in ADR): sr 16000, n_fft 1024, hop 512, n_mels 64 (fmin 20, fmax 8000), log with small epsilon, dataset-level standardization using **training-normal** statistics only, saved into the model card.
5. Model: convolutional autoencoder on log-Mel patches (e.g., 64 Mel × 32–64 frames), small bottleneck, trained with MSE on normal data only. Seed everything; log to TensorBoard.
6. Evaluation: ROC-AUC, pAUC at FPR ≤ 0.1, and PR-AUC — per machine type, per machine ID, and for the held-out ID set. Include score histograms for normal vs anomalous.
7. Implement the NumPy and Torch log-Mel twins in `pulsecheck-dsp` and test that they match within tolerance; cross-check against librosa.
- **Gate:** metrics reproducible across two seeded runs (within small tolerance); AUC clearly above 0.5 for each starter machine type; results compared against the published DCASE 2020 Task 2 autoencoder baseline for the same machine types, with honest notes wherever we are below it; phase report written.
- **Stretch (only if gate passes comfortably):** try a classification-based detector (auxiliary machine-ID or section classification with an anomaly score from classifier confidence/embeddings), which has often outperformed plain autoencoders in DCASE challenges. Keep the AE as the default unless the alternative is clearly better and exports to ONNX cleanly.

### Phase 2 — Noise robustness and domain shift
1. Evaluation matrix (`eval_domain_shift.yaml`): MIMII SNR levels (6, 0, −6 dB), MIMII DUE source vs target domains (only if `COMMERCIAL_USE: no`, due to its NC license), ToyADMOS2 speed and mic variations, plus synthetic shifts: added room-tone/background noise, simulated mic distance (gain + mild low-pass), and gain offsets.
2. Augmentations: time masking, frequency masking, background noise mixing at controlled SNRs, random gain, and **mild** time-stretch/pitch shift (a few percent) to simulate RPM variation. Document why large pitch shifts are invalid (they move fault-relevant frequencies).
3. Compare baseline vs augmented models on the full matrix; produce a table and degradation plots.
4. Tune the quality-check thresholds from Section 7.2 using intentionally bad recordings (clipped, quiet, silent, noisy) and record final values in an ADR.
5. Simulate per-asset calibration: for a machine ID, use a few normal clips as "baseline," then measure how often held-out normals cross `watch_z` and `anomaly_z` (target false-alarm rate documented) and how many anomalies are caught.
6. Export to ONNX, write `model_card.json` (feature config, normalization stats, training-normal error distribution, metrics, dataset licenses), run `parity.py`.
- **Gate:** augmented model degrades less under shift than baseline on most matrix cells (report all cells, including where it doesn't); ONNX vs PyTorch max abs diff on outputs below 1e-4 on the fixed test set; quality checks reject 100% of the deliberately bad fixtures; model card complete.

### Phase 3 — Backend, persistence, inference service
1. Implement schema from Section 5 with Alembic migrations; test upgrade and downgrade on a real Postgres container.
2. `ModelRegistry` loads all models in `model_registry/` at startup (lifespan), validates `model_card.json` feature config matches `pulsecheck-dsp`'s config, and refuses to start on mismatch.
3. Implement services and routes from Sections 6–7. Inference via `run_in_threadpool`.
4. Upload limits: max file size and duration from config; only WAV accepted; validate headers.
5. End-to-end parity test: a fixture WAV scored through the API must match the score from `ml` evaluation code for the same file.
- **Gate:** all endpoints covered by integration tests; parity test passes; p95 `/diagnose` latency under 1.5 s on CPU for a 10 s clip on a typical laptop (measure and record); OpenAPI generated cleanly.

### Phase 4 — Frontend studio and guided UX
1. Dashboard of asset cards: name, category icon, status badge, last score, sparkline of recent scores, "Run Diagnostic" button.
2. Recorder: permission flow with clear explanations, position guide (illustration + text per category), 3-2-1 countdown, 10 s capture with live level meter and live spectrogram preview, pre-upload quality warning, re-record option.
3. Results page: score gauge, status with plain-language summary, spectrogram canvas with anomaly overlay (highlighted time spans and bands), band and time highlight list in plain words ("low rumble", "high hiss"), interactive checklist (checkable items, "why" expanders), feedback dialog, "log maintenance" and "record follow-up" actions.
4. Asset page: trend chart with status thresholds drawn as lines, timeline of runs/feedback/maintenance, baseline management, threshold suggestion banner.
5. Mobile-first layout, accessible (keyboard, labels, contrast, no color-only status — always text too), works in light and dark mode.
6. Uncalibrated and rejected states have their own designed screens, not error toasts.
- **Gate:** Playwright e2e with fake mic covers: create asset → record 3 baselines → build baseline → record diagnostic → view result → submit feedback → log maintenance. Manual test checklist completed on iOS Safari and Android Chrome over HTTPS and recorded in the phase report.

### Phase 5 — Packaging, testing, release
1. `docker compose up` starts everything; backend runs migrations on start; `make seed-demo` loads sample assets and runs.
2. `.env.example` documents every variable.
3. `samples/` contains only WAVs whose license allows redistribution (MIMII is CC BY-SA 4.0 — include attribution; do not include MIMII DUE clips in a repo that may be used commercially).
4. README: what it is, screenshot/GIF, quickstart, HTTPS-on-LAN guide, how recording works and best practices, architecture diagram, model card summary, limitations and safety disclaimer, dataset attribution and licenses, contributing guide, roadmap.
5. Open GitHub issues for roadmap items (see Section 10).
- **Gate:** fresh clone → `cp .env.example .env` → `docker compose up` → demo works in under 10 minutes on a clean machine; all CI green; tagged `v0.1.0` release.

---

## 9. Decision Records (ADRs)

Create `docs/adr/NNNN-short-title.md` for each decision using this template:

```markdown
# NNNN — Title
- Status: accepted | superseded by NNNN
- Date: YYYY-MM-DD
## Context
What problem or constraint forced a decision.
## Decision
What we chose, concretely (versions, values).
## Alternatives considered
Each option and why it lost.
## Consequences
What becomes easier, harder, and what would trigger revisiting.
```

**Required ADRs (minimum):**
1. Monorepo with uv workspace and shared `pulsecheck-dsp` package
2. PyTorch for training, ONNX Runtime for serving
3. FastAPI + SQLAlchemy 2.0 async + PostgreSQL
4. Local filesystem storage behind an interface
5. Next.js + generated OpenAPI types
6. Raw PCM capture via AudioWorklet with browser voice processing disabled
7. Feature configuration (sample rate, FFT, hop, Mel bins, bands)
8. Normalization strategy (fixed reference, no per-clip peak normalization)
9. Leakage-safe split strategy
10. Convolutional autoencoder as baseline model
11. Per-asset z-score calibration and the 0–100 score formula
12. Quality-check thresholds
13. Synchronous inference (no task queue) and its revisit trigger
14. Accelerometer is stored and summarized, not scored, in v1
15. Rule-based checklist engine in YAML
16. Dataset license handling and which weights are distributable

---

## 10. Datasets and Licensing

Document in `docs/datasets.md` with citation text for each:

| Dataset | Content | License (verify at download time) | Use |
|---|---|---|---|
| **MIMII** (Hitachi) | 16 kHz, 16-bit recordings of valves, pumps, fans, slide rails; normal + anomalous; real factory noise at multiple SNRs | CC BY-SA 4.0 | Phase 1 primary; distributable weights with attribution |
| **MIMII DUE** | Fans, gearboxes, pumps, slide rails, valves with source/target domain shifts (speed, noise) | CC BY-NC-SA 4.0 | Phase 2 evaluation; **non-commercial only** — if trained on, weights must carry the NC restriction |
| **ToyADMOS / ToyADMOS2** | Miniature cars and trains with damaged shafts, gears, tires; varied speeds, mics, noise | Verify on the official page before use | Phase 2 domain-shift testing |
| **Air Compressor Fault Dataset** | Healthy + Bearing, Flywheel, LIV, LOV, NRV, Piston, Riderbelt | Verify source and license; ask the user if unclear | Optional: supervised fault-type research, later roadmap |
| **Drill bit / CNC datasets** | Acoustic and vibration tool-wear signals | Verify per source | Roadmap only |

If any license is unclear, stop and ask the user before downloading or training on it.

**Roadmap issues to open:** supervised fault-type hints using the air compressor dataset; MinIO/S3 storage backend; background re-scoring when a new model version ships; multi-user auth; higher-rate vibration via external sensors (e.g., ESP32 + accelerometer over WebSerial/HTTP); PWA offline capture; classification-based detector if not adopted in Phase 1.

---

## 11. Environment Variables (`.env.example` must include)

```
POSTGRES_USER=pulsecheck
POSTGRES_PASSWORD=change-me
POSTGRES_DB=pulsecheck
DATABASE_URL=postgresql+asyncpg://pulsecheck:change-me@db:5432/pulsecheck
AUDIO_STORAGE_DIR=/data/audio
MODEL_REGISTRY_DIR=/app/model_registry
MAX_UPLOAD_MB=10
MAX_CLIP_SECONDS=15
MIN_CLIP_SECONDS=5
QC_CLIPPING_RATIO_MAX=0.001
QC_RMS_DBFS_MIN=-55
QC_SILENCE_RATIO_MAX=0.5
DEFAULT_WATCH_Z=2.0
DEFAULT_ANOMALY_Z=3.0
MAX_SUGGESTED_WATCH_Z=4.0
CORS_ORIGINS=http://localhost:3000
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api/v1
LOG_LEVEL=info
```

---

## 12. Definition of Done (whole project)

- [ ] Every phase gate passed and every phase report written
- [ ] All required ADRs exist and match the code
- [ ] `pulsecheck-dsp` is the only feature-extraction implementation, with parity tests
- [ ] No dataset files in git; licenses and attributions documented
- [ ] Bad recordings are rejected with actionable guidance, never scored as faults
- [ ] Checklists never assert a definitive fault; safety disclaimer visible in UI and README
- [ ] Fresh-clone demo works via Docker Compose in under 10 minutes
- [ ] CI green: lint, types, unit, integration, migrations, e2e

**Begin with Phase 0. Write `docs/phases/phase-0-plan.md` first, then scaffold.**
