# Phase V4.2 | Fault recovery under a strict false alarm budget

1. Preserve ce2ce9f. Reproduce V4.1 controls in isolation. Track stages in HANDME_V42.md.
2. Validate matched draws, labels, score direction and false alarm controls on development data. Separate manual research controls from the user-facing mel-db-1 detector.
3. Compare low-cost calibration, distances, quality, time and operating conditions. Run small-scale learning only after reproducible baselines. Exclude target labels from all fitting.
4. Use machine-grouped validation, paired intervals and expanded draws to test finalists. Keep tradeoffs and failures visible.
5. Retain the existing application unless all scientific gates pass. Run the full local suite and CI, preserve main and submit the research branch for review.

Three concurrent workers operate in waves with exclusive files and centralized gated commits. No dataset, weights or per-recording outputs in Git. Historical Phase 1 and independent validation gates remain open.
