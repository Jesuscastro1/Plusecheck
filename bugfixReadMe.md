# Audit bugfix record, 2027-01-01

All 20 audit findings are fixed on `feature/pulsecheck-v4.4`, one commit per phase.
A sixth commit, `910a156`, closes gaps found by the verification pass. CI passed on
GitHub for that commit, in both the
[push run](https://github.com/Jesuscastro1/Plusecheck/actions/runs/53204899032) and the
[pull request run](https://github.com/Jesuscastro1/Plusecheck/actions/runs/53204902703).

## Summary

| # | Severity | Files | Status | Fix |
| --- | --- | --- | --- | --- |
| 1 | Medium | `backend/app/monitor.py` | Fixed | Accepts WAV and WAVEX; other formats get a clear error |
| 2 | Medium | `backend/app/monitor.py`, `frontend/v4/app.js` | Fixed | Any saved baseline except the current one can be restored |
| 3 | Medium | `ml/src/pulsecheck_ml/evaluation/evaluate.py` | Fixed | Added `--trained-manifest` and `--original-test-only`; new clips no longer crash scoring |
| 4 | Medium | `README.md`, `ml/src/pulsecheck_ml/data/manifest.py`, `splits.py`, `training/train.py` | Fixed | Manifest commands need `--force` to overwrite; README uses separate paths |
| 5 | Medium | `backend/app/server.py` | Fixed | Logs requests and tracebacks without tokens or bodies |
| 6 | Medium | `backend/app/monitor.py`, `packages/pulsecheck-dsp/src/pulsecheck_dsp/personal.py` | Fixed | Stores one compressed float32 map per scan and rebuilds the rest |
| 7 | Medium | `frontend/package.json`, `frontend/eslint.config.mjs`, `.github/workflows/ci.yml`, `tools/research/v4_smoke.cjs` | Fixed | Lints `v4/` and runs the browser smoke test in CI |
| 8 | Low | `backend/app/server.py` | Fixed | A second Windows server cannot share port 8765 |
| 9 | Low | `backend/app/server.py` | Fixed | Rejects malformed tokens before reading the body |
| 10 | Low | `backend/app/server.py` | Fixed | Removed the unused `server.timeout` |
| 11 | Low | `backend/app/server.py` | Fixed | Prints the loud VM reminder at startup |
| 12 | Low | `ml/src/pulsecheck_ml/data/download.py` | Fixed | Connections dropped mid-read get all eight attempts |
| 13 | Low | `local_ai/__main__.py`, `README.md` | Fixed | Ctrl+C behavior is documented, and running jobs are saved |
| 14 | Low | `local_ai/runtime.py` | Fixed | A failed unload no longer blocks the fallback model |
| 15 | Low | `backend/app/monitor.py`, `backend/pyproject.toml` | Fixed | Added the `semantic` extra; failures are logged |
| 16 | Low | `pyproject.toml`, `backend/pyproject.toml`, `ml/pyproject.toml` | Fixed | Direct imports are declared; `psutil` and `filelock` are runtime dependencies |
| 17 | Low | `frontend/v4/app.js`, `frontend/v4/index.html` | Fixed | The UI accepts 5–15 reference recordings |
| 18 | Low | `scripts/tasks.py`, `.github/workflows/ci.yml` | Fixed | Routine logs go to ignored `.cache/verification` |
| 19 | Low | `.gitignore` | Fixed | Ignores `.claude/` |
| 20 | Low | `README.md`, `.env.example`, `scripts/tasks.py`, `frontend/src/lib/project.ts`, `docs/` | Fixed | Docs and settings match the code; `make dev` starts the app |

## Changes by phase

### Phase 0: data safety (`d34dbdf`)

- `pulsecheck-manifest` and `pulsecheck-split` stop if the output file exists. Pass
  `--force` to replace it. The guard is in these commands because `download.py` never
  writes manifests.
- README writes local manifests to ignored `ml/data/interim/`. The committed
  `splits.csv` lists `id_04` clips that the three-ID download does not fetch, so
  `pulsecheck-train` gained `--manifest` to use the local file.
- `tasks.py` logs to `.cache/verification`. Use `--record` to save milestone evidence in
  `docs/verification`. `--local-log` still works but has no effect.

### Phase 1: evaluation and logging (`a2415af`)

- To score an existing Phase 1 run:
  `pulsecheck-evaluate <run> --manifest ml/data/manifests/splits-phase1.csv`.
- To score it on the larger set: add
  `--trained-manifest ml/data/manifests/splits-phase1.csv` and use `splits.csv` as the
  manifest. Add `--original-test-only` to limit scoring to the original test clips.
- The report includes `clips_without_stored_score`. A missing score for an original test
  clip is still an error, because it means `scores.json` is incomplete.
- The server console shows each request line and the traceback for unexpected errors.

### Phase 2: dependencies and CI (`cbe3ab8`)

- `uv sync --all-packages --extra cpu --extra semantic` installs the optional manual
  ranking libraries. Default `cpu` and `cu128` installs resolve to the same packages as
  before.
- `frontend/v4` was reformatted with Prettier, so its diff is larger than the fix.
- `tasks.py smoke` needs installed Google Chrome. The script had been failing since V4.4
  added a button ahead of the one it clicked. It now checks both.

### Phase 3: state, storage and server (`bb53fdb`)

- **Storage format:** new scans store a zlib-compressed float32 dB map in
  `scans.maps`. A 30 s test scan dropped from 4.67 MB to 0.20 MB. Older JSON rows stay
  readable and are not converted. An older version of the app cannot open new scans.
- API responses still contain every map, so this reduces disk use but not transfer size.
- Port reuse is off on Windows only. Linux and macOS keep it, where it allows quick
  restarts and does not let two servers share a port.
- The request limit rose from 120.0 to 120.1 MB so that 15 maximum-size clips fit with
  their metadata.
- Ctrl+C in the local worker starts no new jobs, then waits for running ones. It used to
  wait and then discard their results.

### Phase 4: documentation

- `make dev` starts `app.server`. The plan named `app.serve`, which does not exist.
- `.env.example` lists only the four settings the code reads. Nothing loads `.env`
  automatically.
- `project.ts` reports Phase 1, which is still open.

## Verification

| Check | Result |
| --- | --- |
| `uv run python scripts/tasks.py check` in the commit hook, every phase | Passed |
| `uv run python scripts/tasks.py smoke` | Passed on Chrome 158, including v1 and v2 restores |
| `uv run python scripts/tasks.py build` | Passed |
| Manifest and split commands aimed at the committed files | Refused; files unchanged |
| Scoring one fan and one pump run on `splits-phase1.csv` | Passed; drift below 3e-07 |
| Scoring the fan run on `splits.csv` as an extension | Passed; 304 clips had no stored score |
| Old and new analysis of a seeded 30 s clip | Identical results and enhanced audio |
| `python scripts/tasks.py dev`, then a second server on Windows | Page served; second server refused |
| 24-bit WAVEX through the decoder | Passed in an automated test |

Scoring reproduced the recorded held-out `id_06` AUC of .3373 for fans and .3582 for
pumps. Both remain below 0.5, so **the Phase 1 gate is still not met**.

Still to check by hand:

- A 24-bit WAVEX file from a real recorder. A generated one worked in Chrome.
- A database from before this change, if one exists elsewhere. This computer had none,
  so old rows were tested with converted data.

## Caveats and follow-up before V4.5

- The 347 existing files in `docs/verification` remain tracked. Many contain local Windows
  paths. Decide which are milestone evidence before removing any.
- The `semantic` extra resolves but was not installed. Ranking with a real model is
  untested.
- Any well-formed token is accepted for a new owner, because each browser creates its
  own. The early check only stops malformed requests.
- `docs/model_card.md` still says no data was downloaded and nothing was measured. Only
  its GPU line was corrected.
- `AGENTS.md` still describes CUDA as unverified. It holds your project rules, so it was
  left unchanged. The CPU default also stays.

## Verification Pass

This section records the state before the four fixes listed under Resolution. Run on 2027-01-01T21:01:42Z against commit `54cc7f2`. Every item was executed again. No production code was
changed. Items not listed here passed.

### FAIL

| # | Finding | Evidence |
| --- | --- | --- |
| 6 | The regression test `test_packed_and_json_maps_give_identical_results` is flaky, so `tasks.py check` and CI can fail at random. It compares WAV bytes, and libsndfile writes the current time into each WAV header. The storage change itself passed: decoded audio, maps and scores match the old code. | 3 of 12 repeated runs failed; `wav()` output differs at byte 60 when called 1.1 s apart |
| 12 | A TLS connection dropped mid-read is not retried. `ssl.SSLEOFError` is an `OSError` but not a `ConnectionError`. All the requested error types do get eight attempts. | `SSLEOFError attempts 1` |
| 14 | An `unload()` failure caused by an unexpected Ollama reply (`KeyError`) still blocks the fallback. The four more likely error types passed. | `KeyError -> ESCAPED` |
| 4 | Related and older than these fixes: the full-archive mode of `download.py` overwrites an existing `provenance.json`, although README says the downloader refuses overwrites. The subset mode merges instead. | A placeholder file was replaced even though the download was then rejected |

### Resolution of the four failures

All four were fixed after this pass, each with a regression test.

| # | Fix | Recheck |
| --- | --- | --- |
| 6 | The test compares decoded audio samples | 0 of 20 runs failed; also passes with every header timestamp forced to differ |
| 12 | Every network `OSError` is retried, including TLS drops | `SSLEOFError attempts 8` |
| 14 | No `unload()` error can block the fallback | `KeyError -> ok` |
| 4 | Full-archive mode refuses a `provenance.json` that describes another download. An identical one is accepted so an interrupted download can resume. | Placeholder file unchanged |

### UNVERIFIED

| # | Check | Blocker |
| --- | --- | --- |
| 4 | Overwrite guard in `download.py` itself | It has no manifest output and no `--force` option. The guard is in `pulsecheck-manifest` and `pulsecheck-split`, and both passed. |
| 14 | Fallback with a real Ollama failure | Simulated only |
| 15 | Ranking with a real MPNet model | The `semantic` extra is not installed |
| 20 | `make dev` through Make | Make is not installed here. `tasks.py dev`, which it calls, passed. CI ran `make lint typecheck test build smoke`. |

Items 7 and 18 were unverified during this pass and have since passed. CI on `910a156`
ran lint, types, tests, build and the browser smoke test on Linux, and uploaded the
`verification` log artifact.

### Limits confirmed

- #9: requests with no token or a malformed one are refused at once. An invented token in
  the right format is accepted, so the server does wait for that request's body.
- #6: an older version of the app fails to open scans saved in the new format.
- #20: `docs/model_card.md` and `AGENTS.md` still contain the outdated lines listed above.
