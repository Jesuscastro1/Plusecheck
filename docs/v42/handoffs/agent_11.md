# Agent 11 | Fault-recovery ensembles

Status: scores complete, common evaluation run. No gate pass. No promotion.

## Method
experiments/v42/ensemble.py. For each outer unit i, every component is z-scored using the
healthy queries of the other five units only, then combined by max or mean. Scores are 4D
(outer, unit, draw, query) so the evaluator's cutoff for unit i also comes from folds that
never saw unit i. Tests check that unit i and fault labels never enter its normalization.

Sets (fixed before scoring this agent):
- A = M12, M3, M10 (Agent 01 complementary banks; 5 draws only, V4.1 cache)
- B = A + BEATs diagonal Mahalanobis
- C = C_M0_max, C_M12_max (Agent 02), BEATs diagonal Mahalanobis (5, 30, 100 draws)

The 2.5 s prefix probe has no cached score and was excluded.

## Results (macro; other-unit transfer, 5% budget)

| Method | Draws | AUC | Worst AUC | FPR | Misses |
|---|---:|---:|---:|---:|---:|
| M12 control | 5 | .9046 | .7339 | .0549 | .4793 |
| E_A_max | 5 | .9036 | .7799 | .0753 | .4670 |
| E_C_max | 5 | .9382 | .7967 | .0596 | .3173 |
| E_C_mean | 5 | .9426 | .7995 | .0556 | .3597 |
| E_C_mean | 100 | .9469 | .8038 | .0515 | .3613 |

E_C_mean vs M12 (5 draws, paired whole-unit bootstrap, 2,000 draws, seed 42): AUC +.038
[.0001, .085]; misses -.120 [-.363, .121]; FPR +.0006 [-.079, .067]. Only the AUC interval
excludes zero, barely. Six machines; intervals are wide.

E_C passes the macro AUC gate only. Set A (Agent 01's banks) does not help: their recovered
faults come with false alarms (pump 04 FPR .24 in E_A_mean, fan 00 .28 in E_A_max).

## Caveats
- BEATs diagonal Mahalanobis entered set C after its development AUC (.912) was already
  visible in the common comparison. This is development-label-informed selection; it
  cannot count as confirmation.
- Fan 00 is the binding unit: AUC .80, misses 72-89%. Worst-unit gate cannot pass
  without fan 00 progress (Agent 07).
- FPR stays just over 5% at the shared cutoff rule; fan 04 and pump 00/02 carry most of it.

## Reproduce
uv run python -m experiments.v42.calibration
uv run python -m experiments.v42.ensemble
uv run python -m experiments.v42.compare
uv run python -m pytest -q ml/tests/test_v42_ensemble.py
