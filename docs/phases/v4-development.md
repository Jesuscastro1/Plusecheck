# V4 development benchmark 001

**Recommendation: keep this score experimental.** The personalized method
improved average ranking by 0.120 AUC over volume alone, yet detected fewer
faulty recordings at a comparable false-alarm rate. It missed 63.6% of
anomalous recordings. The proposed AUC, worst-unit and sensitivity targets
were missed. No confirmation or Phase 1 gate decision follows.

## Evidence

Run from the project root with the MIMII 6 dB data installed. Set
`$env:OPENBLAS_NUM_THREADS=1` then run
`uv run python -m experiments.v4.development`. See the
[registry](../../experiments/v4/development.json) for code hashes, cutoffs,
draw ranges, timing, confidence intervals and per-machine metrics. The commit
identifies the base tree. Uncommitted benchmark files are identified by hash.

The benchmark scored 208 distinct recordings on each of six development
machines against five predetermined draws of five healthy references.
All 30 enrollments passed. Zero of 1,248 distinct queries failed the
quality gate. The 6,240 paired scores per method are repeated measurements.
RMS uses the same accepted recordings, repeated unchanged across draws.
The optimized scorer reuses query spectra and checks its first accepted
score against the full analysis for every machine and draw.

| Unit | Personalized AUC | Draw range | RMS AUC |
| --- | ---: | ---: | ---: |
| Fan 00 | .574 | .514-.597 | .694 |
| Fan 02 | .949 | .943-.954 | .324 |
| Fan 04 | .783 | .711-.882 | .964 |
| Pump 00 | .919 | .843-.968 | .674 |
| Pump 02 | .550 | .513-.569 | .927 |
| Pump 04 | .978 | .974-.986 | .452 |
| Macro | .792 | | .673 |

| Metric | Personalized | RMS |
| --- | ---: | ---: |
| Machine bootstrap 95% AUC interval | .658-.934 | .484-.855 |
| Average precision | .788 | .771 |
| Standardized partial AUC through 10% FPR | .715 | .739 |
| Global development cutoff | 4.43736 | .005874 |
| False-positive rate | 5.00% | 4.94% |
| Sensitivity | 36.4% | 48.3% |
| Leave-one-machine-out cutoff range | 4.013-4.540 | .005806-.005898 |

Cutoffs were fit and evaluated on development data, so the operating rates
are descriptive. Preserve exact float cutoffs in the registry, as rounding
can change ties. Sensitivity at machine-specific ROC points in the registry
is diagnostic only. The global cutoff is shared across machines per method.
No shared source paths within a draw or identical enrollment/query waveforms
were accepted. Session independence, shifted overlaps and real-world noise
robustness remain unverified. See the [protocol](v4-validation.md).
