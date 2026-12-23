# Operating conditions and acoustic states

Run `uv run python -m experiments.v41.states` after building the development cache. E016 and E017 segment one-second windows on the six previously inspected MIMII units. The two-cluster method fits on the reference bank only. Use the saved example timelines in [states.json](../../experiments/v41/states.json) for review. Unknown windows fall back to the general reference, keeping all queries scored. No window is counted as an independent recording.

| Comparison | AUC | Worst | False alarms | Misses | Queries with unknowns | State matched |
|---|---:|---:|---:|---:|---:|---:|
| Unconditional | .8867 | .7771 | 6.54% | 49.67% | — | — |
| Rule | .8956 | .8186 | 6.98% | 55.30% | 0% | 97.63% |
| Two clusters | .8917 | .8104 | 7.44% | 50.87% | 50.18% | 46.91% |

Neither candidate reduced both error rates. Cluster membership is specific to the fitted bank. Transition labels, shaft speed and independently identified loads are missing. No classification accuracy can be established.

The local application keeps the user-declared mode, device and position as the comparison boundary. Guided recordings add a descriptive quarter-second timeline from signal level and changes in frequency balance, displayed in the technical view. A label match cannot verify the physical setup. The app never switches to a fitted cluster automatically.
