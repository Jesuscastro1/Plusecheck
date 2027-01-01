# PulseCheck V4.2 — Agent 03 HANDME

## 1. Current objective

Compare healthy-only personalized distances under the common protocol. No release or promotion decision.

## 2. Repository state

[Plusecheck](https://github.com/Jesuscastro1/Plusecheck), feature/pulsecheck-v4.2, baseline ce2ce9f2dfacc7e2cd66f2852978e3cd433217d7. Shared branch. Lead owns integration, worktrees and remote verification per HANDME_V42.md.

## 3. Environment

Windows, uv project environment, CPU, NumPy, SciPy and threadpoolctl. Uses .cache/v41 and writes .cache/v42. No keys or GPU needed.

## 4. Completed work

Twenty distances for all 5, 30 and 100 common draws. D_shrink50 was specified before scoring. It divides the squared Mahalanobis distance to the healthy mean by 256 before taking the square root. Covariance combines 50% within-target variance and 50% within-source variance plus an identity floor of 1 squared dB. Five target residuals are scaled by sqrt(4), and 25 residuals from the five other development reference banks by sqrt(20). A positive-definite 30-dimensional solve avoids covariance inversion. Only permitted healthy references enter these estimates. The query matrix never fits a transform.

## 5. Agent status

Score production complete. The lead owns shared evaluation.

## 6. Experiment results

See experiments/v42/distances.json for bank hashes and run times. All 20 score tensors were finite for each draw count. Combined generation took 0.55, 0.97 and 3.36 seconds respectively including file writes and primary stress checks. These are offline batch times. Peak memory and device latency were not measured. No trained weights. One FP64 mean and 30 residual vectors require 63,488 bytes before factorization. Median absolute score changes averaged 0.0426 and 0.0650 for the flagship when one and two references were artificially raised 6 dB. This feature-space stress leaves the state selector fixed and cannot represent actual machine faults.

## 7. Research decisions

Controls include mean Euclidean, cosine and cityblock, existing M1-style floored MAD and M9 diagonal, pooled robust within-unit MAD, six covariance blends and OAS shrinkage on four independent contrast dimensions. Welch distances include closest one, mean of two and three, median, log-mean-exp soft minimum at 1 dB, nearest among two acoustic-state matches, and a median prototype. Acoustic-state matches lack verified operating labels. No tuning by query label.

## 8. Failed experiments

No scoring failures. Sandbox denied pytest cache writes.

## 9. Running processes

None from this agent.

## 10. Remaining work

Report common results with all losing variants retained, grouped uncertainty and six-machine limitations. Seek actual operating labels.

## 11. Data restrictions

Development units 00, 02 and 04 only. Keep enrollment, audio and score caches local. No independent evaluation.

## 12. Tests

Two tests passed covering rank deficiency, numerical agreement, variance floor, isolation from unrelated queries and ordering. Ruff lint and format passed.

## 13. Next model instructions

Run uv run python -m experiments.v42.distances and uv run python -m pytest -q ml/tests/test_v42_distances.py. Supply the three distances{draws}.npz caches to the common evaluator. Positive means more anomalous in every scorer. Preserve D_shrink50 as the original flagship.

## 14. Final completion criteria

Independent reviewer verifies fold-level pairing, evaluation, reproducibility and release gates. No scores imply a diagnosis.
