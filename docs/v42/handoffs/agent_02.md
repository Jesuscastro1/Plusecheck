# Agent 02 | Calibration from five healthy references

Status: scores complete, common evaluation run. No promotion.

## Method
experiments/v42/calibration.py. For each unit and draw, each of the five references is
scored leave-one-out against the other four with the same M0, M1 or M12 scorer. Query
scores are normalized per draw: robust z (median/MAD of the 5 self-scores, floored),
ratio to median, offset from max, ratio to max. The 5% cutoff is then transferred from the
other five units' normalized healthy queries (evaluate.threshold). Query labels and query
scores never touch the self-scores (tested). Raw scores reproduce baseline{5,30,100}.npz.

The transform is monotonic within a draw, so per-draw AUC is unchanged by construction.
Calibration can only move false alarms and misses, not the AUC or worst-unit AUC gates.

## Results (macro, other-unit transfer, 5% budget)

| Method | Draws | FPR | Misses | vs raw |
|---|---:|---:|---:|---|
| M12 raw | 5 | .0549 | .4793 | control |
| C_M12_max | 5 | .0494 | .4497 | FPR under 5%, -3.0 pt misses |
| C_M0_max | 5 | .0515 | .3657 | best miss rate, FPR just over 5% |
| C_M1_max | 5 | .0512 | .3700 | |
| C_M12_maxratio | 30 | .0496 | .4371 | 2/5 gates (AUC, FPR) |
| C_M0_max | 100 | .0505 | .3923 | |

Offset-from-max-reference normalization is consistently the best kind. No method passes
all five gates; misses remain 37-45% against a 20% limit. Robust z was worst (5-point MAD
is too noisy). All variants retained in experiments/v42/comparison.json.

## Interpretation
Consistent with Agent 01: about 600 of 1,438 M12 misses looked threshold-related, but the
largest recovery here is ~3-11 points of misses. The remaining gap is a ranking problem
(scores overlap healthy) and needs better features (agents 05, 07, 08) or complementary
banks (agent 11), not cutoff work.

## Reproduce
uv run python -m experiments.v42.calibration
uv run python -m experiments.v42.compare
uv run python -m pytest -q ml/tests/test_v42_calibration.py
