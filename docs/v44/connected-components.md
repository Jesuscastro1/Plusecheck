# Signed connected component experiments

Run `python -m experiments.v44.events` and `python -m pytest -q ml/tests/test_v44_events.py`. [Results](../../experiments/v44/events.json) retain both frozen synthetic splits, category recall, control rates, boundary errors, overlap metrics, and mean component measures. The results below concern synthetic localization only.

## Rules and variants

The V4.3 reference uses absolute log-power deviations divided by the larger of 1.4826 MAD and 2 dB. Positive and negative changes grow separately. Original seed and growth thresholds are 6 and 4. Single-frame events require three connected bands or a peak of 10. CC0 preserves eight neighbors and a one-gap bridge, CC1 removes diagonal edges, CC2 keeps eight neighbors and adapts the seed per band to max(6, median query z + 4). These three call the original detector directly.

CC3 restricts diagonal growth to 100 Hz per hop. CC4 floods signed weak support from connected strong frequency-ridge markers using a priority queue ordered by maximum bottleneck evidence. CC5 restricts growth to local frequency maxima. CC3 through CC5 use immediate neighbors without gap bridges, so their comparisons also include removal of bridging. Each groups at least four peaks within one Mel bin of the anchor, of the same direction, with gap tolerance max(32 ms, 10% of median period). Nearby unrelated tones may still group. Multiple ridge cells in one frame of one region flag ambiguity. Plateaus can also cause this flag.

For each region, cell weight equals hop seconds times its own Mel edge spacing in Hz. The sum of weights measures occupied seconds times Hz on the grid. This differs from bounding-box area and from adding overlapping analysis windows. Integrated evidence sums z times each weight. The reported normalized score divides that integral by occupied area to avoid automatically favoring large components. Cell count, peak and unweighted mean are separately recorded. These descriptive quantities are neither calibrated probabilities nor independent evidence across overlapping frames.

CC6 concatenates CC0 and [short bursts](transient-detection.md). Duplicates count as extras. Historical one-to-one assignment maximizes match count with time and frequency IoU each at least .05, breaking ties by summed rectangular IoU. Full-band candidates can match broadband targets only. They still count toward false positives on tonal and control clips. Historical geometry does not check direction. New track probes require the correct sign.

## Historical synthetic evaluation, 112 clips

| Method | Precision | Recall | F1 | Mean time IoU | Mean frequency IoU |
|---|---:|---:|---:|---:|---:|
| CC0 baseline | .58407 | .55000 | .56652 | .83469 | .54087 |
| CC1 four neighbors | .60550 | .55000 | .57642 | .83469 | .54087 |
| CC2 adaptive | .75862 | .55000 | .63768 | .83469 | .54087 |
| CC3 Hz-limited | .55932 | .55000 | .55462 | .81207 | .54087 |
| CC4 watershed | .01664 | .55000 | .03231 | .76620 | .52177 |
| CC5 ridge | .01632 | .53333 | .03167 | .81039 | .60945 |
| CC6 burst union | .53374 | .72500 | .61484 | .80166 | .65170 |

CC6 marked 70% of controls and generated 14.1 false events per control minute. Full-band correctly matched bursts increase aggregate frequency IoU by construction. CC4 and CC5 split noisy support excessively. CC1 lost development F1 (.35573 vs .37975). No variant warrants replacing CC0 in production.

## Additional track probes

Seed 44018 supplies eight 2 s recordings per condition with a separate reference set. CC0 caught 8/8 gradual increases, 8/8 slow linear drifts, 8/8 sustained carrier reductions and 5/8 short end events. CC2 caught only 1/8 reductions, consistent with adaptation suppressing persistent evidence. CC5 missed all eight end events. CC0 and CC3 each merged two crossing tones into one match per recording. CC3 flagged all eight merged regions as ambiguous. CC4 and CC5 each matched 14/16 crossing boxes with four extras. The crossing targets share bounding rectangles. A split box cannot prove track identity, and swap counts remain unknown. Ambiguity markers cannot guarantee identity through a mono crossing. These probes are development evidence and have no independent confirmation.
