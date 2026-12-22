# V4 independent evaluation protocol, revision 1

Frozen before V4 scoring. All previous 666 combinations are exploratory.
Do not select a winner by reusing confirmation results. Preserve historical
Phase 1 zero-shot requirements separately.

## Separation

Within each fan or pump development fold, train and normalize only on source
machine training recordings. Hold out each MIMII 00, 02, 04 in turn for
development. Keep previously inspected 06 exploratory only. Freeze one method,
its code, reference count, seeds, normalization, quality filters and numeric
threshold in the registry before any independent evaluation. Use development
only to set the threshold, choosing the lowest score cutoff meeting macro FPR
at most 5% (inclusive positive decision). Report leave-one-machine-out cutoff
range on development as a stability diagnostic. Never fit on queries.

Keep DCASE 01/03/05 sealed. Before any release for scoring, verify machine
identities across datasets, session provenance, source hashes and nonoverlap
including shifted windows. Split entire recordings before windowing.
Reject shared sources or sessions between roles. Exact duplicates were checked
historically, but session and shifted-overlap evidence is missing. Confirmation
remains blocked. Collect independently recorded sessions with machine, device,
load, speed, distance and orientation metadata and more independent machines.

## Comparisons

Run zero-shot separately with no target references. Personalized evaluation
uses five healthy target training recordings per draw and five predetermined
draws (0 through 4) without replacement within draw. Freeze ordered reference
and query manifests before scoring. Use identical eligible queries across
algorithms and draws. Report quality rejection separately and compare accepted
scores only on matched sets. Reject a comparison if eligibility differs.

Compute recording-level ROC-AUC, average precision (stepwise PR area),
standardized partial ROC area through 10% FPR, maximum empirical sensitivity
at 1%, 5%, 10% FPR, and sensitivity, FPR and FNR at the frozen cutoff.
Average draws within machine, then weight machines equally. Report worst
machine, draw range and descriptive 95% percentile intervals resampling whole
machines together with all their recordings and draws (2,000 samples, seed 42).
Six machines cannot establish deployment reliability. Report each family too.
Engineering targets are macro AUC >= 0.90, minimum >= 0.80, macro FPR <= 0.05
and macro sensitivity >= 0.80 at the same cutoff. No retuning after inspection.

Keep simulated speech, music, ambient noise, gain, contaminated enrollment
and gradual drift separate from field evidence. Test real changes in device,
distance, angle, load and speed in fresh sessions. These tests are pending.

## Independent recommendations at freeze

Personalization is promising with insufficient evidence. Universal detection
failed the historical requirement. Localization and enhanced playback need
independent event labels and listener studies. Drift alerts, diagnostic advice,
device robustness and field reliability are blocked by missing validation data.
