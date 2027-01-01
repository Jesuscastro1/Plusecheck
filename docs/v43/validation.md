# Development verification

The fixed six machines have influenced prior designs. The split isolates target
queries within each fold but does not provide a new machine or session test.
We did not open DCASE or reserved DUE. The embedding teacher was not retrained.
Session correspondence, pretraining overlap and real fault localization remain
unknown. No qualification or Phase 1 gate change.

The baseline rebuild checks decoded waveform uniqueness, healthy-only enrollment
and the frozen teacher cache. Score checks use rank sums with mean ranks for
ties and four-cell bincounts independent of the original sort and slicing.
The DSP reviewer separately checked fold exclusion and target shifts.
Average precision is the sum of recall increments times precision at tied
score endpoints. Partial AUC at 5% uses linear ROC interpolation with chance
mapped to 0.5. Oracle recalls are the last empirical points within budget.
Rank metrics are per draw then averaged within units. Counts aggregate over
draws before per-unit operating rates. Units have equal macro weight.

Paired percentile intervals resample six unit deltas 2,000 times with seed 42.
They describe the inspected sample. Shared source fits, small sample size and
selection limit inference. Draw standard deviations measure reference sensitivity.
The 30 and 100 draws overlap. Sessions are unknown, so no session interval or
independent sensitivity claim is supported. No threshold met both targets.

The live research prototype was exercised using a temporary in-memory database
and synthetic WAV in headless Chrome 158 at mobile and desktop widths. Enrollment,
analysis, maps, playback and history passed. The new filtered endpoint and
rollback were tested through the service. Client microphone hardware, remote
HTTPS, physical devices and production deployment were not tested.
