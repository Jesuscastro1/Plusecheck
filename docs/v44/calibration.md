# Threshold transfer and probability calibration

The historical C0 100-draw oracle at 5% FPR is .7764 versus .6387 transferred. C4 keeps that ranking but reduces false alarms to .0422 at recall .5962. C7 trades ranking for a small recall gain over C4. These results come from the checked-in V4.3 comparison. Repeated draws do not give more machines. C1, gain splitting and leave-one-out ratios were already screened in [V4.3](../v43/calibration.md).

The new distance study uses an equal mixture of average absolute deviations from the reference medians of envelope and Welch dB spectra. Its other-unit cutoff uses a 5% healthy budget. It differs from historical M12. The medoid study chooses five actual examples greedily minimizing total nearest L1 distance in the 20-band state space. Neither target query labels nor scores select references. Results are in [banks](../../experiments/v44/banks.json).

MIL uses a separate same-family calibration unit. Its 108 healthy recordings permit at most five calibration positives. Platt logistic regression uses both classes on that unit. The classifier operating point is still set on logits. A negative learned slope can reverse rank and is retained as a transfer warning. No distance was labeled as a probability.

Top-k Brier fell from .3022 to .2400, NLL from .9647 to .6685 and 10-bin ECE from .2126 to .0881. GroupNorm 64 Brier instead rose from .3209 to .3788. Pooled top-k AUC was .6021 versus macro .6448. Scale and location differ by unit. Pooling predictions across separately trained folds can obscure this shift.

See [tables](tables.md) and [diagnostics](../../experiments/v44/diagnostics.json). Quantiles are 5/25/50/75/95 percentiles by class. Overlap sums the smaller mass per shared histogram bin across 15 bins. Plot traces sample at most 121 points. Historical distributions pool bank repetitions for visualization only. ECE uses 5, 10 and 20 equal-width bins. The target prevalence in service is unknown.
