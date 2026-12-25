# Research and monitor boundaries

The application uses 16 kHz mono samples, a fixed five to fifteen recording
profile and log Mel deviations. No training module or research ensemble runs
inside the service. The backend retains owner scoping, the original waveform,
stored maps and the baseline revision used for each scan. Existing profiles keep
their stored reference. New profiles choose an actual clip minimizing summed
mean absolute band dB distance, breaking ties by sample hash. Numerical
comparison uses per-band and scalar medians. A medoid is not time aligned.

A new machine has no reference. Fewer than five clips provide insufficient
evidence. Review can reject quality, inconsistency or an outlier and request
re-enrollment. Suspect machines have an explicit possible contamination flag
on provisional profiles. Verification is a user attestation. Replacing a
reference requires confirmation and, for suspect or unknown condition, a
maintenance note. Rollback selects an earlier immutable revision and restores
its original status. Subsequent enrollment allocates a fresh version. No scan
updates a baseline. No validated population reference exists, so its field is null.

Signed components support separate event markers and optional filtered playback.
History matches current to previous events separately in the last three scans
by minimum-cost one-to-one assignment. Direction gates overlap and drift, then
duration, magnitude and period refine the match. Progress compares magnitude
to past matched magnitudes with a 1 dB or 10% deadband. Ambiguous assignments
can swap identities. No component tracking or causal inference is implied.
Recording-level EWMA, slope and cumulative change remain descriptive.

Manual retrieval requires compatible reviewed sources and a user observation.
Condition mismatch suppresses evidence. An exact catalog match concerns the
reported symptom. It cannot confirm a mechanical cause. For unresolved concerns
consult manufacturer guidance or qualified inspection.
