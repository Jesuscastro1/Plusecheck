# Reproduction ledger

From the repository root with the workspace synchronized, run each suffix below
after `uv run python -m experiments.v43.`. Set OPENBLAS_NUM_THREADS and
OMP_NUM_THREADS to 1. Starting revision 7f4741c, with V4.3 code on the feature branch.
Do not regenerate V4.2 outputs. For the real-audio rows use manifest.json and
existing development-only V4.1 features, V4.2 scores and teacher cache.
For synthetic rows use the input digests embedded in the outputs.

| ID and module suffix | Hypothesis and configuration | Runtime and result | Decision and next action |
|---|---|---|---|
| A replay | Ten-second V4.1 inputs still agree, deterministic, six units | 95.85 s, 1645 unique clips matched | Retain. Verify sessions independently. |
| B–E compare | Threshold pooling or shape can recover recall. Five references, 5/30/100 draws, seed 4100+d for secondary banks | 0.32/1.40/4.59 s for score rebuild and comparison after loading. Process peak 248287232 bytes. See comparison.json | Both finalists increased misses. Reject promotion and improve reference diversity. |
| P conditions | Fixed provisional bank 1, perturbation seed 43. Shape should suppress pure gain. | Per-unit seconds in conditions.json. App AUC .78852. | Preserve raw amplitude. Validate physical repeats. |
| L localization | Hysteresis separates events. Synthetic seeds 430119/432937. | 3.21/1.98 s. Evaluation F1 .5665. | Keep experimental. Add transient branch. |
| S pooling | Resolution and sparse evidence can help short events. Development seed 430119. | 4.89 s. See pooling.json. | No substitution. Evaluate on new parameters. |
| F report | Inspect overlapping distributions. Three diagnostic clusters, seed 43. | Descriptive tables and figures from previous rows, no separate inference | Fan 00 median missed scores below cutoff. Collect condition labels. |

Run replay, compare and conditions before report. Localization and pooling run
independently. Generated checkpoint and plotting inputs stay in .cache/v43.
The application replay resumes by unit and invalidates checkpoints on relevant
source or manifest changes. Compare writes each completed stage. Repeating the
short comparison rebuilds all stages. Model size is inapplicable to the DSP
monitor. The score replay uses cached embeddings and excludes teacher inference.
No end-to-end teacher memory or latency figure follows from these timings.
