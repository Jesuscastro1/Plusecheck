# PulseCheck V4 experiment registry

Search here by question before starting another run. Each JSON summary carries its ID, owner, input and settings, command, timing, outcomes, limitations and recommendation. Memory is null where unmeasured. The Git field names the input revision. For reproduction use this branch with the V4 sources and the locally preserved research inputs. The prototype commit is 71b10aa. Early measurements preceded the correction to the frequency labels and repetition metadata. Those changes leave the recording score unchanged. Treat code hashes in run summaries as historical fingerprints.

| ID | Question | Evidence |
|---|---|---|
| v4-dev-001 | Five healthy clips vs raw volume | [development](development.json) |
| v4-dev-002 | Clip count, duration and median profile | [sweep](sweep.json) |
| v4-dev-003 | Does a cutoff transfer to another machine? | [thresholds](thresholds.json) |
| v4-dev-004 | Other five-draw controls | [controls](controls.json) |
| v4-features-001 | Spectral features and reference contamination | [features](features.json) |
| v4-preview-001 | Actual screen highlights and recording level | [preview](preview.json) |
| v4-archive-id04 | Replayed statistical and spatial methods | [models](models.json) |
| v4-hybrid-cosine | Fixed spectral, CNN and BEATs combinations | [hybrid](hybrid.json) |
| v4-synthetic | Localized synthetic events and enhancement | [events](events.json) |
| v4-drift-001 | Gradual drift and repair | [drift](drift.json) |
| v4-manual-001 | Review-controlled citations and abstention | [manual evaluation](manual_eval.json) |
| v4-offline-browser | Archived graphs in Chrome | [browser](browser.json) |

Run commands at the repository root with the workspace environment active. Check the [validation protocol](../../docs/phases/v4-validation.md) before using any input. Never score the sealed set as part of routine reproduction. Some scripts refresh a summary in place, so run comparisons in a separate working copy if preserving original timings. Keep audio, downloads and raw arrays outside Git. The registry test checks unique IDs and required reporting fields.
