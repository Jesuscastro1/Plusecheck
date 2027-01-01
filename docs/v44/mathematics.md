# Mathematical decisions

For each 400-sample Hann window, square complex magnitude to get power. Log power differences in the application use 10 log10(P2/P1). Amplitude ratios use 20 log10(A2/A1) because power is proportional to amplitude squared. Research features use natural logs, not displayed dB. Padding the FFT to 1024 samples refines the grid without extending the 25 ms observation.

For logits s and n valid windows the smooth max is log(sum exp(s)) - log(n). Duplicating the entire bag leaves this value unchanged. Its derivative is softmax(s). Top-k divides by min(3,n). Attention weights are softmax of a learned projection over valid embeddings. A linear classifier of the weighted embedding equals a weighted sum of instance logits because the weights sum to one. Normalize only valid observations. Reject empty bags.

Signed event support uses distinct masks by direction. Integrated strength sums dimensionless standardized evidence times seconds times Hz. It depends on area. See [components](connected-components.md) for alternative rules and crossing ambiguity.

Given m healthy calibration scores and budget a, let k = floor(ma). Move one representable step above the (k+1)th largest score, then accept scores at or above this cutoff as positive. Ties can reduce the realized calibration FPR. The constraint applies to calibration only. Oracle recall maximizes recall over reachable points at a fixed within-unit FPR. It cannot select a deployable cutoff.

AUC counts positive-negative comparisons with half credit for ties. The partial AUC integrates through the interpolated 5% point and standardizes against a random classifier. Brier averages squared probability error. NLL averages negative log probability assigned to the observed class. ECE weights each bin's absolute confidence gap by its count. Paired intervals resample six machines with replacement 2000 times using the V4.2 index matrix. Overlapping training sets and development selection weaken interval interpretation.
