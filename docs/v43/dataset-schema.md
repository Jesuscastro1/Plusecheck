# Versioned acoustic records

[Schema](../../experiments/v43/recording.schema.json) is exported from
[Python contracts](../../experiments/v43/schema.py). Validate with Recording
to enforce interval ordering, Nyquist, duration, paired interventions and
confirmation evidence. Unknown fields stay null. Null events mean unannotated.
An empty list means reviewed without marked events. No inferred repairs.

Group machine, session, near duplicates and before/after pairs before splitting.
Use separate source training, enrollment, calibration, development and untouched
evaluation groups. Exclude unknown sessions from independent session claims.
For V5 use the Encoder interface for self-supervised window embeddings, Metric
for disjoint contrastive pairs and few-shot references, and BagModel for
multiple-instance or temporal convolutional window and recording predictions.
Collect independently verified symptom intervals and repair outcomes first.
These are contracts only. No V5 network was trained.
