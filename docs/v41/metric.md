# V41-E008, E009, E010 and E035 • CPU development controls

Run uv run python -m tools.research.v41_metric. See experiments/v41/metric.json for draw-level and aggregate scores. The six MIMII fan and pump development units use five frozen draws of five healthy clips with the same 208 queries per unit. This yields 1,248 unique queries. Draws repeat those observations and are not independent. The code excludes every query path from every enrollment. No id_06 or independent confirmation was evaluated.

| Method | Six-unit mean ROC AUC | Two id_04 units |
|---|---:|---:|
| RMS | .8694 | .7996 |
| Envelope | .8867 | .9152 |
| Welch | .8595 | .8887 |
| BEATs nearest cosine | .9009 | .9244 |
| BEATs mean prototype cosine | .8996 | .9109 |
| Euclidean | .9065 | .9150 |
| Manhattan | .9083 | .9165 |
| Median and robust scaling | .9072 | .9186 |
| Source diagonal metric | .9113 | .9227 |
| Enrollment diagonal Mahalanobis | .9122 | .9217 |
| Envelope and BEATs | .9142 | .9404 |
| V2 latent cosine | unavailable | .9384 |
| V2 and envelope | unavailable | .9517 |
| V2, envelope and BEATs | unavailable | .9462 |
| V3.1 latent cosine | unavailable | .9356 |
| V3.1, envelope and BEATs | unavailable | .9451 |

E008 learns inverse scales from within-unit variance of healthy enrollment vectors on the other two same-type machines only. The variance is shrunk halfway toward isotropy. This metric discounts variable coordinates without treating healthy machine identity as a fault. E009 uses a mean center and enrollment-only shrinkage or median controls. E010 reuses frozen BEATs iter3 plus AS2M embeddings. E035 adds envelope distance in dB divided by 100 to cosine distance, with optional CNN latent distance from archived V2 and V3.1 predictions. A common multiplier of ten preserves two-way ordering. Query labels enter evaluation only.

Six-unit envelope and BEATs average precision was .8906, standardized partial AUC .7985 and descriptive sensitivity at up to 5% false positives .6667. These values cannot set an operating threshold. The two-unit CNN results cannot establish a six-unit improvement. Caches limit CNN comparisons to id_04. No new encoder training, metric negatives, YAMNet, PANNs, AST, V3.0, triplet training, model distribution or license claim. The CPU run took 71.61 seconds including waveform I/O, with 5.67 ms spent fitting source scales. Cached embeddings exclude encoder inference. Check licensing and independent performance before adoption.

Ruff passed. Two tests passed for leakage rejection, healthy-unit shifts, finite distances and matching. Pytest reported a sandbox cache permission warning.
