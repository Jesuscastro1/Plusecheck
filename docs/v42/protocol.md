# V4.2 independent evaluation freeze

Agent 12. Freeze revision 1 at V4.1 base ce2ce9f. No independent evaluation
data are released. The following rules apply before scores are accepted.

## Scope

Only MIMII 6 dB fan then pump, each 00/02/04, channel zero 16 kHz ten
seconds. Keep prior 06 out. MIMII CC BY-SA 4.0 requires attribution and
license review for redistribution. DUE is research-only (CC BY-NC-SA 4.0),
outside this benchmark. HAASD is blocked by unresolved terms. DCASE remains
sealed and untouched. Cached BEATs features are exploratory. Verify cache
identity, recording alignment, dimension and finite nonzero norms. A cache
hash cannot prove encoder training provenance, commercial rights, or absence
of overlap with pretraining. No model distribution is authorized here.

## Frozen partitions

Reproduce V4.1 exact attempt4-folds.csv target_test row order (208 per
unit), enrollment draws 0 through 4 and ranks 0 through 4. Validate against
the original manifest and waveform hashes. Split by physical unit outside
personalization and by complete recording before any windowing. Reject
duplicate raw files, decoded channels, reference/query intersections or
unhealthy references. Check near duplicates separately. Session IDs and
source timeline offsets are absent. Shifted duplicates and session isolation
remain unproven and preclude independent confirmation.

Keep five original banks for primary comparison. Secondary uses the lead's
common deterministic 30-draw banks and 100-draw expansion where possible,
identical for finalists and comparators. Never select rows per algorithm.
One cube is 6 x draws x 208, labels 6 x 208. Larger scores mean greater
anomaly. No sign choice based on target labels. Reject nonfinite scores,
mismatched identities or durations and missing branches.

## Selection and calibration

Keep A healthy-reference personalization separate from B supervised and C
unfamiliar-unit results. Hold out one entire outer machine. Select adjustable
settings only by inner unit folds among the remaining five. Refit source
transforms on permitted data only. No target labels, queries, fitted
statistics, transductive embeddings or shared sessions may enter selection.
Only authorized healthy references from the target are available for A.
Do not reuse a threshold fit on test queries. Historical comparison uses
smallest inclusive cutoff with at most 5% source healthy macro false alarms.
Engineering target is strictly below 5%. Use score >= cutoff consistently,
including ties. ROC-derived recall at 1/3/5/10% is diagnostic only.

## Reporting

Use the shared lead metrics for all official metrics and independently
replay operating decisions and ranks. Preserve confusion counts per unit
and draw. Report macro, worst and family metrics, including AP and partial
areas. Rejected or abstained faults count as misses. Report explicit healthy
rejection plus worst-case healthy failure rate treating abstention as failure.
Never let coverage loss improve the acceptance claim. Use paired whole-unit
bootstrap with 2,000 draws, seed 42, for descriptive 95% percentile intervals.
Average draws inside each physical unit. Repetitions are not extra machines.
Report runtime, memory and size separately, distinguishing cached evaluation
from encoder inference. Prior development use, multiple comparisons and
overlapping calibration sets prevent confirmation claims.

Require macro AUC >= .920, worst AUC >= .820, FPR < .05, FNR <= .20 and
sensitivity >= .80. Preserve all machine failures, five-reference enrollment,
audio inspection and mobile feasibility. No diagnostic claim. Require
independent provenance, reproducible raw-to-decision replay and field
evidence before release.
