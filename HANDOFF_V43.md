# PulseCheck V4.3 Handoff

## Current Objective
Reproduce development evidence and improve personal acoustic monitoring.
## Starting Commit
7f4741c7ea8243dd79bf4e84a22459fcfd81d702 (recovery/v4.2-7f4741c)
## Current Branch
feature/pulsecheck-v4.3
## Latest Commit
Implementation fa533f8 and experiments 18ca057. Resolve documentation HEAD via git log -1 --oneline.
## Working Tree Status
Pre-existing V4.2 progress, experiments, local AI queue, README, log and tooling edits.
## Environment
Windows, uv workspace, Ollama loopback.
## Available Hardware
Ryzen 5 3600, 16 GB RAM, GTX 1660 Super 6 GB.
## Local Qwen Availability
Local tags confirmed. See docs/v43/local-qwen.md.
## Current Agent Responsibilities
Lead integration and calibration, DSP researcher localization, local Qwen test proposals.
## Dataset Locations
ml/data/raw/mimii and ml/data/manifests
## Protected Evaluation Data
Leave DCASE and reserved DUE untouched.
## Cached Artifact Locations
.cache/v41, .cache/v42, .cache/v43
## Git Instructions
Keep unrelated changes separate. No automatic merge or force push.
## Completed Work
Recovery, raw replay, application changes, synthetic studies, checks and report.
## Remaining Work in Priority Order
Validate independent sessions. Collect transient labels. See docs/v43/research-backlog.md.
## Exact Next Commands
```powershell
git status --short
git log -3 --oneline
uv run python scripts/tasks.py check --local-log
git push -u origin feature/pulsecheck-v4.3
```
## Continuation Prompt
Resume from experiments/v43/progress.json and the V4.3 plan. Preserve Phase 1 gate.

## Experiments Completed
1645 decoded development recordings matched. Both controls reproduced at all bank counts.
## Confirmed Bugs
Opposite-direction recurrence and unrelated global progression reproduced.
## Resolved Bugs
Signed matching and medoid tests pass. Chrome smoke passed at both widths.
## Experiments Running
None. All bounded trials completed.

## Experiment Results
C0 matched. C4 lowers macro false alarms but increases misses on every unit.
C7 harms fan 04. Application AUC .78852. Event F1 .5665. See docs/v43/tables.md.
## Rejected Approaches
No threshold or score promotion. No machine-specific correction.
## Important Mathematical Decisions
Source-only cutoffs. Paired resampling over six units. Signed Mel components.

## Remaining Bugs
Transient misses, nuisance highlights and possible identity swaps under overlap.
## Test Results
307 Python passed, optional ONNX skipped, one frontend passed. Build, lint,
types, Chrome smoke and two commit checks passed in the local workspace.
## Outstanding Errors
No known failing local check. No new independent unit or device test.
## Files Requiring Attention
docs/phases/v43-report.md, docs/v43/validation.md and experiments/v43/progress.json.
Preserve prior V4.2 changes. Verify git status and remote before continuing.
