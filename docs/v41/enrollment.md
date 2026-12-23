# Enrollment, microphone and component comparisons

## Reproduce

From the repository root, run the following in order with the local V4 development audio and manifest. The first command writes feature arrays to ignored .cache/v41. The second writes study.json and the frozen candidate inputs for independent replay. The final command generates robustness.json. Reference and test clips must be distinct. No confirmation files are used.

```powershell
uv run python -m experiments.v41.cache
uv run python -m experiments.v41.study
uv run python -m experiments.v41.robustness
```

## Healthy enrollment

Each cell is average ROC-AUC across six units and five paired reference draws. The same duration is applied to both the reference and query. A short prefix is a view of its original recording. No artificial sessions were created.

| Seconds | 1 clip | 2 | 3 | 4 | 5 | 10 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.5 | .8385 | .8594 | .8782 | .8666 | .8660 | .8753 | .8757 |
| 5 | .8513 | .8765 | .8914 | .8803 | .8795 | .8871 | .8874 |
| 10 | .8674 | .8890 | .8970 | .8886 | .8867 | .8955 | .8983 |

Three 10-second recordings missed 54.27% of faults versus 49.67% for five. Adaptive enrollment stopped at three or four if maximum mean absolute distance to the bank median was below 1.5 dB, otherwise at five. It used 3.17 clips or 31.7 seconds on average and missed 54.47%. Zero benchmark rejections were applied. The clinical utility of a smaller bank has not been demonstrated. The paired non-inferiority goal from the plan remains unconfirmed. Keep five samples and permit optional checks during collection. Source duration rules out 15- and 30-second trials on these files.

For E006, shifting 32 modulation bins up 18 dB in 0, 1, 2 or 4 of ten recordings gave .8955, .8957, .8973 and .8990 AUC. This probes median resistance to a narrow synthetic disturbance. It does not validate enrollment with actual faults.

## Component study

All entries below use the same six development units. A cutoff is fitted to the other five units at a 5% ceiling. Unlike the separate calibration script, this screen excludes threshold ties where necessary. M2 retains all queries by design. M5 approximates state with closest band profile. M9 uses diagonal variance from references. See [learned distances](metric.md) and [state matching](states.md) for separate experiments.

| Variant | AUC | Worst | False alarms | Misses |
|---|---:|---:|---:|---:|
| M0 envelope | .8867 | .7771 | 6.54% | 49.67% |
| M1 robust band scaling | .8924 | .7780 | 6.36% | 37.90% |
| M2 advisory only | .8867 | .7771 | 6.54% | 49.67% |
| M3 remove broadband gain | .8000 | .5165 | 7.78% | 84.50% |
| M4 adaptive | .8981 | .8298 | 7.10% | 54.47% |
| M5 closest state | .8682 | .7579 | 6.45% | 64.63% |
| M6 envelope and nearest Welch | .9046 | .7339 | 6.27% | 48.87% |
| M7 add spectral kurtosis | .8747 | .7176 | 5.34% | 59.20% |
| M8 add transient summary | .8840 | .7611 | 6.08% | 50.40% |
| M9 diagonal metric | .8808 | .7955 | 6.17% | 43.50% |
| M10 level normalization | .8771 | .7309 | 7.93% | 70.17% |
| M11 category threshold | .8867 | .7771 | 13.80% | 42.53% |
| M12 fixed mixture and reference offset | .9046 | .7339 | 5.49% | 47.93% |
| M12 without envelope score | .8726 | .6221 | 5.46% | 56.13% |
| M12 without Welch | .8867 | .7771 | 6.05% | 42.93% |

Removing the M12 offset gives M6. The other two removal tests leave the offset unchanged and give the remaining component unit weight. Adding Welch raises average AUC while degrading worst-unit performance. Thirty additional deterministic enrollment resamples from the same pool gave M0 .8942 versus M12 .9203, but M12 worst .7339 and missed faults 44.57%. Resampling does not supply new equipment.

## Gain robustness and recording guidance

Use [robustness.json](../../experiments/v41/robustness.json) for all settings. The gain screen uses the first draw on all 1,248 recordings. Additive dB shifts model amplitude change without simulating physical distance. No tested peak would clip. Each path is calibrated against its own unperturbed healthy source units.

| Gain shift | Raw false alarms | Compensated false alarms |
|---|---:|---:|
| −12, −9 or −6 dB | 100% | 7.10% |
| −3 dB | 96.1% | 7.10% |
| 0 dB | 6.33% | 7.10% |
| +3 dB | 97.4% | 7.10% |
| +6, +9 or +12 dB | 100% | 7.10% |

Full compensation missed 80.83% of abnormal recordings. Removing the entire level difference can hide actual faults. On a separate 144-clip subset, simulated coloration reduced raw-path reliability to 84.7% false alarms and gain modulation to 69.4%, versus 11.1% matched. Compensation reduced those two rates to 8.3% and 15.3%. Echo, Gaussian noise, resampling, compression and speed were also simulated. There were no actual room, distance, microphone, speech or music trials.

The customer path preserves raw V4 scoring. It estimates broadband shift from the median of active band differences relative to the first current reference. A difference above 3 dB prompts position confirmation. Above 6 dB it also recommends investigating gain. Residual shape, quiet gaps, clipping and level spread add context. No single-clip SNR or distance estimate is asserted. Experimental thresholds are advisory. The V4 quality limits and mode checks remain active.
