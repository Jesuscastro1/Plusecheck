# Encoder sensitivity and channel usage

Run `uv run python tools/research/receptive.py` after screening V2 and V3.1.
The per-run values in `experiments/phase-2/receptive.csv` cover three seeds
(42, 1337, 2026), two machine types and three development folds per model.
Each run uses its own training statistics and all 16 healthy source validation
clips, excluding the padded last patch. No target audio enters the probes.

At the central latent position, differentiate the sum of squared activations
over eight channels with respect to standardized input. Sum squared gradients
over patches and one axis, then count positions between the 5th and 95th
percentiles of cumulative sensitivity along the other axis, inclusive.
This emphasizes patches with strong gradients. The measurement describes
one latent position in evaluation mode. It does not measure decoder context
or event accuracy.

| Mean over 18 runs (range) | V2 | V3.1 |
| --- | ---: | ---: |
| Mel positions covering central 90% | 10.22 (9-12) | 11.28 (9-13) |
| Frames covering central 90% | 10.22 (10-11) | 11.00 (10-13) |
| Channels always zero out of eight | 0.56 (0-2) | 0.06 (0-1) |
| Mean absolute Pearson correlation | 0.556 (0.366-0.792) | 0.300 (0.131-0.466) |

Correlations use all unordered pairs of nonconstant channels across patches
and spatial positions. Overlap makes these descriptive measurements dependent.
Zero activation on this subset does not establish permanent channel death.

Both encoders have nominal 15 by 15 support. V3.1 covers a smaller fraction
of the Mel axis (8.8% versus 16.0%) despite slightly larger measured spans.
Lower redundancy did not predict better screening performance. Across the
18 paired run summaries, mean recording AUC fell from 0.6422 to 0.5980 and
V3.1 won four comparisons. Multiple architectural changes confound attribution.

The strongest positive matched change in the seed 42 id_04 screen was D7
versus V3.1 (+0.0455 macro AUC). Fan declined from 0.866 to 0.863 while pump
rose from 0.213 to 0.307, still inverted. Repeat that single dilation change
across folds and seeds, holding patch duration, training data and scorer
fixed. Compare against the dense five-row kernel with the same nominal
frequency extent to test whether spacing matters. Retain V2 as a cost
control. Selection across many variants leaves this finding exploratory.
