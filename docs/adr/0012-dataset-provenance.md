# 0012 — Bounded downloads and independent dataset licensing

- Status: accepted
- Date: 2026-12-16

## Context

The user chose MIT for code and non-commercial research. Official MIMII starter
archives exceed the brief's 5 GB approval threshold.

## Decision

Keep code MIT. Check official record 3384388 license metadata at download time,
print CC BY-SA 4.0, record provenance, validate published archive size/checksum,
preflight ZIP paths/links/size/overwrites and extract only under the chosen root.
Default to metadata inspection; require `--download` and an explicit byte budget.
No download over the current budget proceeds. Approval for 17.82 GB is pending.

## Alternatives considered

Committing data violates the brief and bloats Git. Automatically downloading a
full archive ignores the size decision. Substituting synthetic data for a real
benchmark would invalidate performance claims.

## Consequences

Data, weights and artifacts are ignored. Manifests may be committed without raw
audio. Weight redistribution is not inferred from the code license. No MIMII
DUE or ToyADMOS2 download is authorized by this implementation.
