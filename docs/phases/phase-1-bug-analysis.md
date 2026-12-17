# Phase 1 — bug and failure analysis

This document collects every bug or failure seen while building and evaluating
Phase 1 (2026-12-16 to 2026-12-17). For each one it gives the symptom, the root
cause, the fix, and how a repeat is prevented. Times and evidence are in
`docs/action-log.md`; diffs are in git history. Model-quality findings are in
section C, after the tooling bugs.

## A. Scaffold session (previous agent; summarised from the action log)

| # | Symptom | Root cause | Fix / prevention |
| --- | --- | --- | --- |
| A1 | Task runner crashed with `UnicodeEncodeError` before saving pnpm output | The Windows console uses cp1252 and cannot print some characters in tool output | The logger writes UTF-8 evidence to disk first and renders unsupported console characters safely |
| A2 | Vitest/esbuild failed inside the sandbox | The sandbox blocked esbuild's lookup in parent directories | Re-run with execution approval; documented in README. Not a code bug |
| A3 | Default uv cache was not writable | Sandbox permissions | `UV_CACHE_DIR` set to the workspace `.cache/uv` |
| A4 | Git whitespace check rejected the verification logs | Raw command output has trailing blank lines | `.gitattributes` exempts only `docs/verification/**` |
| A5 | A patch context mismatch during a quality-check edit | The edit's context was stale | Re-applied as a whole, no partial edits |

## B. Tooling and pipeline bugs (this session)

| # | Symptom | Root cause | Fix | Prevention |
| --- | --- | --- | --- | --- |
| B1 | `uv run --extra cu128 pulsecheck-download` exited at once: "Extra `cu128` is not defined" | The torch extras are declared on the `pulsecheck-ml` member, but `uv run` at the workspace root resolves the root project, which has no extras | Run `uv sync --all-packages --extra cu128` once, then plain `uv run` | README shows the sync step. CI and the Makefile use `--extra cpu` (CI green since 5024435) |
| B2 | GPU test failed: "Expected a torch.device with a specified index" | `torch.cuda.set_per_process_memory_fraction` rejects a bare `cuda` device | `prepare_device` resolves `cuda` to `cuda:<current>` | `test_gpu_training_is_capped_and_reproducible` |
| B3 | Ruff B008 on `device=torch.device("cpu")` defaults | A function call in a default argument | Module-level `CPU` singleton | Ruff runs in pre-commit and CI |
| B4 | Subset download ran at about 10 clips/min | Zenodo caps each connection at roughly 0.45 MB/s, and the 64 KB reads cost about 28 HTTP requests (each a new TLS handshake) per 1.8 MB clip | Parallel workers, each with its own range connection | Throughput is logged in the action log |
| B5 | **About 15.7 GB went over the network for about 4.3 GB of clips** | An 8 MB `BufferedReader` buffer: each seek to a member header discarded the buffer and pulled another 8 MB, about 4× each clip's size | `RangeReader.prefetch` fetches exactly one byte window per member (header + data); later reads come from that window | Live check: 3 clips needed 5.9 MB, fetched 6.5 MB including the ZIP index. `test_range_reader_reads_local_zip_member` covers the reader |
| B6 | Ruff B023: closures bound loop variables | The fetch function was defined inside the per-archive loop | `MemberFetcher` class | Ruff |
| B7 | The Phase 1 report was emptied mid-edit (`UnicodeEncodeError: '\u2264'`) | My edit script called `Path.write_text` without `encoding`. On Windows that defaults to cp1252, and the file is truncated *before* encoding fails | Restored from git and re-written in UTF-8. Repo code reading or writing text now always passes `encoding="utf-8"` (`train.py` configs and feature JSON were the remaining gaps) | Rule in this document: always pass an explicit encoding on Windows |
| B8 | Two corrupted lines in the Phase 1 report ("robustness to## Real-data gate", a stray "ty claim is made.") | My edit script computed slice indices, then did a length-changing `replace` on the status line, then sliced with the stale indices | The report was rewritten from scratch | Caught by the independent doc reviewer. Edits now go through the Edit tool or a full rewrite |
| B9 | A scratch script failed: "Python was not found" | Plain `python` in Git Bash resolves to the Windows Store alias, not the workspace interpreter | Use `uv run python` | Documented here |
| B10 | Attempt 3 download stopped after 48 clips: `HTTP Error 429: TOO MANY REQUESTS` | Six parallel connections making one request per clip tripped Zenodo's burst rate limit | `RangeReader._get` retries 429/5xx and timeouts with exponential backoff (honouring `Retry-After`); 4 workers by default. Partial `.part` files are deleted and the run resumes from verified files | Resumable design: provenance is only merged after a fully successful run, and the old provenance was backed up first |
| B11 | Status text contradicted the evidence (README "blocked on download approval", AGENTS "pending", report "no audio downloaded") | Docs were not updated in step with the runs | README, AGENTS and report rewritten from verified artifacts | The close-out checklist includes a status cross-check |
| B12 | CRLF warnings on every commit | Python on Windows writes `\r\n` | Harmless: `.gitattributes` (`* text=auto eol=lf`) normalizes in git | None needed |
| B13 | "Remote CI not verified" | No GitHub CLI in use | Checked via the API with the stored credential (never printed): CI succeeded for a7dac01, b4227ea, 5024435, a6f161a and a65183b | Re-check after each push |

## C. Model and evaluation findings

| # | Observation | Cause (evidence) | Response |
| --- | --- | --- | --- |
| C1 | Attempt 1 AUCs as low as 0.36 on seen units, and it never stopped early | **Underfitting.** Only 1,021 parameters, a 4-channel bottleneck, and validation loss still falling at the 50-epoch cap | Attempt 2: AE (32, 64, 8), 65k params. Pump id_00 rose from 0.36 to 0.72 |
| C2 | Pooled AUC below 0.5 (fan 0.31, pump 0.41) | **Unit offset dominates.** The 300 held-out id_06 normals have the highest error of all (median fan 0.231, pump 0.421), so they outrank every anomaly | Report per ID and per split (ADR 0009). Pooling is not a meaningful number |
| C3 | Held-out unit below chance (fan 0.34, pump 0.36) | Reconstruction error measures distance from the *training units*, not fault-ness. id_06's anomalies sit closer to the training distribution than its normals do | Structural; the per-asset baseline is the planned remedy (onboarding experiment in the report) |
| C4 | Pump Attempt 2 hit the 100-epoch cap | The cap was too low for the larger model | Attempt 3: cap 200, patience 15 |
| C5 | Pump id_02 fell from 0.75 to 0.61 with the larger model | A known autoencoder failure: more capacity can also reconstruct anomalies well. Test sets are small (±0.05–0.08) | Attempt 3 adds data and a third training unit. Watch per-ID results, not only averages |
| C6 | Fan id_00 pAUC 0.49 | Subtle faults on a known-hard unit (the DCASE AE baseline is also weakest here); a few healthy clips score as high as the worst faults | Needs more data or a better score; tracked in Attempt 3 |
| C7 | Shared model per family | By design (`train.py:63,80`) | The per-ID rows are labelled "per-ID evaluation of a shared model" |
