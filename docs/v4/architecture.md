# V4 local prototype architecture

The static browser client uses Web Audio for a 12-second microphone capture or accepts WAV files. Position comparisons stay in the browser. For monitoring it sends JSON with base64 WAV to the loopback Python server. The server checks origin and host and scopes records to a random browser bearer token. SQLite retains the token hash. This is a single-computer research tool. Anyone with access to the browser profile or database can read private data.

## Contracts, version 1

Use HTTP on 127.0.0.1:8765. Prefix paths with /api. Send Authorization with Bearer and 64 random lowercase hex characters. POST requires application/json. A 400 gives an error string, 403 denies access, and 404 also hides resources owned by another browser. The UI creates and persists the key. No audio or authorization headers appear in request logs.

| Method and resource | Contract |
|---|---|
| GET or POST /machines | List owned records or register manufacturer, model, category, mode, device, position, condition (normal or suspect) and optional age. Returns an opaque id and baseline version. |
| GET or DELETE /machines/{id} | Read or delete with cascading scan, profile and audio removal. |
| POST /machines/{id}/enrollment | Send clips, verified boolean and optional repair note. Returns review reasons, state and version. Each accepted submission creates an immutable version. |
| GET /machines/{id}/baseline | Ordered versions, per-clip hashes, review metadata, profile and maintenance note. |
| POST /machines/{id}/analyze | Send clip, matching mode, device and position, optionally a human symptom label in observation. Upload and analysis are atomic. Returns maps, scores, events, evidence, quality and trend. |
| GET /machines/{id}/history | Scan summaries in submission order. |
| GET /analyses/{id} | Full result. Add /events, /explanations or /report for the corresponding JSON subset. |
| GET /analyses/{id}/audio/{kind} | Float WAV of original, enhanced, reference or event id. Original means channel zero resampled to 16 kHz before enhancement. Reference plays the first accepted clip. |

Each WAV is bounded at 6 MB, 5–30 seconds and 16–96 kHz with one or two channels. All monitoring features run in shared DSP. The backend never needs training artifacts. A scan is compared to both current and first profiles. Its original_score measures change against the first profile even when that profile was provisional. A new operating condition needs a separate registration. No automatic updates. Versions store their own profile and one reference waveform. Other enrollment files are discarded after processing. Exact repeated queries within a version cannot count as recurring evidence.

## Storage and limitations

The local file .cache/monitor.sqlite3 contains unencrypted audio, notes and numerical maps. Retention applies to the whole machine since registration, enrollment or last scan. Expiration runs on authenticated API requests. Deleting does not guarantee erasure from backups. One lock serializes local database operations. Full histories and JSON heatmaps are unsuitable for large fleets. The development server has no remote identity system, TLS, quota, internet exposure or multi-user hardening. Do not expose it on the network.

The optional [manual adapter](../phases/v4-manuals.md) reads an administrator-controlled JSON array from PULSECHECK_CATALOG. The application independently filters manufacturer, exact model, type and confirmed symptom. It quotes passages as inert text. No symptom means no cause suggestions. If a separately provisioned environment has sentence-transformers, Chroma and a local copy of multi-qa-mpnet-base-cos-v1, PULSECHECK_MPNET may point to that directory. The adapter normalizes 768-dimensional CPU embeddings and indexes title-prefixed passages in an ephemeral cosine collection keyed by path and content. Replace models in a new directory and restart. Ranking cannot admit an unsupported entry. The SDK bridge was tested with mocks only. The installed environment has neither optional library. No provider calls, crawling, generation or verified manuals are included.
