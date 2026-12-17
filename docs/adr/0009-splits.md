# 0009 — Two explicit evaluation protocols without source leakage

- Status: accepted
- Date: 2026-12-16

## Context

The brief requests both same-unit held-out recordings and a held-out machine-ID
test. Those are different protocols: same-unit evaluation necessarily shares
machine IDs with training; unseen-unit evaluation must not.

## Decision

For each dataset/type, hold out the highest sorted machine ID completely as
`test_unseen`. Remaining IDs put normal files into approximately 60% training,
20% validation, 20% `test_seen`, ordered by a seed+content-hash digest. Their
anomalies belong only to `test_seen`. At least five normals per development unit
and at least two IDs per type are required. Every anomaly is in a test set.

Reject duplicate paths or content hashes, unknown labels/splits, anomalies in
training/validation, and any held-out ID crossing into development. Split before
patching. Verify source hashes again immediately before training.

## Alternatives considered

Random patch splitting leaks recordings. Pooling seen and unseen results hides
generalization failures. Group-disjoint validation would need a different unit
allocation and would not measure the specified same-unit reconstruction setup.

## Consequences

Report `test_seen` and `test_unseen` separately, alongside machine/type/domain
groups. Do not describe same-unit validation as identity-disjoint. Revisit the
fixed held-out-ID choice for a leave-one-unit-out study after the first real gate.
