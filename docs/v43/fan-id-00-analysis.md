# Fan id_00 failure analysis

Source cutoff 1.434. Groups use the fraction of banks firing on each query, split at half. Units are dB for level and median-centered Welch distance. Envelope peak is the strongest non-DC modulation bin in Hz. These are descriptive proxies only.

| Group | Clips | Score p10 / median / p90 | Level | Shape distance | Envelope peak |
|---|---:|---|---:|---:|---:|
| Healthy | 108 | -1.64 / -0.46 / 1.01 | -46.27 | 2.31 | 7.81 |
| Usually missed | 89 | -0.67 / 0.47 / 1.64 | -45.59 | 1.74 | 46.88 |
| Usually detected | 11 | 0.91 / 1.76 / 2.80 | -40.82 | 2.84 | 42.97 |

Across banks recall spans 0.0% to 86.0%. The five highest healthy mean scores belong to query indices [174, 110, 139, 116, 178].

Mean standardized component scores in healthy, usually missed and usually detected groups

- calibration:C_M0_max  -0.553, 0.906, 2.062
- calibration:C_M12_max  -0.485, 0.220, 1.928
- baseline:diagonal_mahalanobis  -0.034, 0.397, 1.539

Three descriptive clusters of median band powers. These are not verified operating states.

- Cluster 0 contains 58 abnormal recordings with mean alert rate 12.38%.
- Cluster 1 contains 29 abnormal recordings with mean alert rate 25.03%.
- Cluster 2 contains 13 abnormal recordings with mean alert rate 38.46%.

No target-specific correction. No independent confirmation. Review the overlap and transferred cutoff in the [plot](diagnostics.png).
