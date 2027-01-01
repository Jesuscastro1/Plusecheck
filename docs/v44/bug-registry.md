# V4.4 audit registry

This is a triage record. Unresolved categories below have no claimed test result. Line numbers refer to the V4.4 tree. The V4.3 [audit](../v43/bug-audit.md) documents earlier reproductions.

## Confirmed defects

**B01, high, fixed.** backend/app/monitor.py lines 56-67 and frontend/v4/app.js lines 265-274 selected channel zero unconditionally. Encode five seconds of silence on the left with a 440 Hz sine on the right. The preview level and input were silent despite a valid channel. Preserve channel zero unless it is exactly silent, then choose channel one. Validate both channels before backend selection. backend/tests/test_v43.py lines 55-68 verifies frequency, RMS and duration at 16, 44.1 and 48 kHz with silent-left and opposite-phase fixtures. Near-silent or DC-only left channels deliberately do not trigger this fallback.

**B56a, low, reporting precision corrected.** experiments/v44/study.py lines 81-82 and report.py lines 111-119. Run the independent AUC assertion on the float32 labels used by BCE. One rank result differed by 7.36e-8 from sklearn due to cumulative floating-point arithmetic. Use integer labels for ranking, and recompute on cached predictions in the report. Independent comparison then passed. Raw fits retain the original training-run precision. No changed threshold or decision.

## Tested risks and prior fixes

- B02, B04, B06, B17. Opposite-phase amplitude, PCM scaling and duration are exercised by the B01 regression. Channel validation rejects invalid samples. No claim of exhaustive format coverage.
- B10, B21-B23, B25, B28-B31. Statistical and architectural limitations. Reproduce with experiments.v44.events and inspect CC0-CC6. A lower seed or relaxed support also admits nuisances. Keep the existing floor and require independent validation. See events.py lines 27-103 and 151-230.
- B24, B26-B27, B32, B33, B37-B38. Track ambiguity and fragmentation are open. Test matched synthetic boxes, nearby repetition and one-to-one onset matching in ml/tests/test_v44_events.py. Boxes cannot measure source swaps.
- B34-B36. Reduced energy now explicitly points to reference playback in frontend/v4/index.html and app.js lines 638-672. Event filtering is available only for increases. Leakage, physical audibility and precise context stopping still need listening tests.
- B39-B42, B47-B48. Prior reference-order fix and contamination risks remain covered by the V4.3 tests and the new bank analysis. Do not silently learn from queries.
- B51-B55, B57-B58, B60, B63, B65-B66, B68-B69, B71, B73, B75. See features.py, study.py, mil.py, report.py, test_v44_mil.py and the machine-cluster intervals. Distinct partitions, exact duplicate checks, valid-only masks, BCE logits, validation restoration and full denominators are implemented. No session identifiers were available to exclude shared acquisition conditions. Numerical gradient checks beyond finiteness remain open.
- B59, B61-B62, B64, B67, B72, B74. Statistical limitations. Seed, normalization and duration comparisons are exploratory. Unit shift, attention on nuisance sounds and synthetic selection remain possible. Use new independently labeled recordings.
- B70. Rebuild caches in reproduction order. Ordered waveform digests and label/metric assertions catch some stale outputs. No full source/configuration fingerprint for every cache yet.
- B79, B87-B90. Scan identity is guarded after audio retrieval. Existing scores remain change indices. No probability display or new diagnoses. Manually review generated summaries. Cross-tab race testing is still open.

## Unresolved audit scope

B03, B05, B07-B09, B11-B16, B18-B20, B43-B46, B49-B50 and B76-B78, B80-B86 need further isolation. The prior stress probes and full suite give partial coverage only. Next tests should include swept out-of-band tones, clipping, DC and edge impulses, gain-shifted duplicates, reference restoration, stale database migrations, concurrent writers, invalid IDs, retention, memory limits and native/export parity. No new defect is asserted for these hypotheses.
