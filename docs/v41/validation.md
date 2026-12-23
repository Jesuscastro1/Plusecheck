# V4.1 independent validation protocol, revision 1

Frozen before candidate selection. Agent 09 owns comparison, independent
of candidate tuning. No historical Phase 1 decision changes.

## A. Regression and E001/E037

Primary M0 is the five-draw clean V4 broadband envelope control (.8867
historical macro AUC). The historical V4 personal mel score is a different
algorithm. Use the original attempt4-folds CSV, MIMII 6 dB fan and pump
00/02/04. For each machine pair the exact 208 full recordings and ordered
draws 0 through 4 with five healthy references at ranks 0 through 4.
Use 16 kHz channel zero. Exclude 06 from development selection. Treat all
six machines as studied. Keep entire recordings together before windowing.
No duplicate audio between references and queries. Earlier hash checks do
not prove independent sessions or rule out shifted overlaps.

Allow target enrollment only. Fit normalization on training or permitted
references. For the no-training benchmark calibrate one cutoff per held-out
machine at <=5% macro false alarms using healthy queries of the other five
machines. Do not tune from the excluded machine. For learned methods separate
source training and calibration by unit and freeze out-of-sample scores.
Threshold folds overlap. Treat all results as exploratory after repeated use
of these units and many comparisons. Select one M12 on development only and
record the exact score file hash. No evidence from B informs its selection.

Compute per-draw ROC AUC, average precision, standardized partial AUC to
10% FPR and operating metrics. Average draws within unit and units equally.
Report ranges, worst unit and 95% percentile bootstrap intervals with 2,000
resamples of entire paired physical machines, seed 42. Intervals condition
on the fitted thresholds. Require matching eligibility and report coverage.
A quality filter must preserve rejected rows. Score both methods on the
accepted subset and count abstentions as errors for coverage-adjusted accuracy.
No positives predicted gives precision zero. Do not infer independent
replication from the 6,240 scores. For additional inexpensive enrollment
screens only use seeds 4100 through 4129, sampling without replacement from
sorted eligible healthy enrollment pools. Preserve five original draws for A.

## B. Confirmation and E038

Blocked by missing evidence. DCASE remains sealed. All MIMII DUE fan and
pump data are reserved on arrival until a metadata-only audit. Require
stable physical IDs across domains, sessions, devices and datasets, source
provenance, nonoverlapping recording intervals and duplication checks. Never
substitute section numbers for physical units. Exclude all previously seen
machines and any ambiguous lineage. If eligible, assign units by SHA-256
of UTF-8 family/physical_id in ascending digest order per family. Reserve
first half rounded up for B, remainder for C. No reassignment on outcomes.
B requires disjoint healthy reference and query sessions. Freeze manifest,
training, preprocessing, thresholds, candidate code and one evaluation
authorization before access. Mark inspected after one pass even on failure.
Report repeated-session dependence. Do not reopen data for selection.

## Other benchmarks

- C compares DUE source and target domains on non-B machines only.
- D pairs reduced enrollment to five references. Require lower paired 95%
  limits above -0.02 AUC and -0.05 sensitivity with no FPR budget breach,
  no worse worst-unit AUC and comparable coverage. These engineering margins
  limit tolerated losses and do not authorize deployment.
- E and F separate simulated device changes from verified microphones and
  operating states. Report mismatch detection and rejected healthy queries.
- G requires event time/frequency labels. Separate injections from field truth.
- H requires physical device sessions. I needs held-out grounded questions.
  J reports runtime by hardware and browser separately from field reliability.

Compare M1 through M11 to M0 before combined M12. Repeat M12 minus each
included component under identical conditions. Report runtime, worst unit,
recall, false alarms, localization and burden separately. Missing comparisons
remain blocked. Prefer simple methods. No validation by selection alone.

## Prespecified C exception before DUE scoring

The lead requested reserving odd DUE sections and DCASE for possible B.
This supersedes the provisional DUE allocation above. Leave every section
except 00 sealed. Odd sections cannot qualify by numbering alone. Require
all B provenance checks above plus demonstrated disjointness from 00.
Exclude section 00 and every linked machine or session from B permanently.
If lineage cannot be resolved, the entire affected family stays ineligible.

Permit only a descriptive domain comparison in section 00 after archive
integrity and waveform duplicate checks. For each family freeze M0 and take
the lexicographically first five source-domain healthy training paths as a
single fixed reference bank. Compare labeled source and target test AUC
separately with that same bank. No threshold fitting, method selection or
training using C. No inference of independent physical units. Shared sessions,
shifted waveform overlap or prior dataset reuse could bias even this result.
This exception provides no evidence toward E038 or independent validation.

## M12 specification

For the fixed candidate compute half the sum of envelope distance to
the median prototype and nearest Welch distance, less half the median
enrollment envelope distance to its prototype. Recompute independently
from raw recordings and compare every submitted score to tolerance 1e-5.
Reject any reference or query mismatch.

## Independent outcome

E001 reproduced all prior per-unit envelope metrics within 1e-8. E037 replay
matched all 6,240 M12 scores exactly. Macro AUC rose from .8867 to .9046.
The paired difference +.0178 had a machine interval of -.0450 to +.0817.
Worst-machine AUC regressed from .7771 to .7339. False alarms reached
5.49% and misses reached 47.93%. Assessment for M12 is no demonstrated
improvement. E038 is blocked. See [results](../../experiments/v41/validation.json).
Run `uv run python -m experiments.v41.validation --candidate .cache/v41/candidate.jsonl`
after generating the candidate with the study script. Without the flag the
script regenerates only E001 and records E037 as pending.

## C track B amendment before any scoring

Add only a separate descriptive track using the first five sorted healthy
target training recordings instead of source references when available.
Keep both test sets identical. Do not combine source and target references.
This track B is part of descriptive benchmark C, never confirmation B.
