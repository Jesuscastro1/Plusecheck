# PulseCheck V4.2 — Agent 06 HANDME

## 1. Current objective

Assess personal enrollment consistency, operating patterns and reference diversity within the healthy-only track. Do not promote from exploratory scores.

## 2. Repository state

[Plusecheck](https://github.com/Jesuscastro1/Plusecheck), feature/pulsecheck-v4.2 from ce2ce9f2dfacc7e2cd66f2852978e3cd433217d7. Shared tree. Integration status and pushes tracked by lead in HANDME_V42.md.

## 3. Environment

Windows CPU, Python via uv, SciPy and NumPy. Uses .cache/v41, .cache/v42 and local MIMII development WAVs under ml/data/raw/mimii. No credentials.

## 4. Completed work

The V4.1 M5 state neighbor and earlier segmentation motivate comparing soft reference blends with fixed and adaptive neighbor selection. Cache ten one-second summaries per clip. Include broad level, spectral descriptors, rising level near the beginning, falling level near the end and steady fraction. These are acoustic patterns, without verified startup or shutdown labels. No temporal labels or operating-state accuracy claims.

Seven methods use common K5 draws. Single median and multiple nearest envelope references, soft and nearest state matching, broad high/low regime classification from the other five units’ enrollment descriptors, a mean prototype with 10% population shrinkage and the prespecified robust healthy mean S_robust. Its weights decrease with positive deviations from median reference dispersion using a 0.25 dB floor. No automatic updates, dropped recordings or customer-facing state claims.

## 5. Agent status

Generation complete. Lead handles paired evaluation.

## 6. Experiment results

| K | Frozen manifest prefix AUC | Diverse selection from 15 AUC |
|---|---:|---:|
| 1 | .8674 | .8824 |
| 2 | .8890 | .8922 |
| 3 | .8970 | .8967 |
| 5 | .8867 | .9040 |
| 10 | .8955 | .9010 |
| 15 | .8983 | .8983 |

The supplement uses five manifest draws only. Each diverse selection sees all 15 healthy recordings, begins with the envelope medoid and adds farthest references. This consumes extra recordings and cannot count as the standard five-reference comparison. The robust consistency check flagged 26 of 30 references altered by a synthetic 6 dB envelope shift and zero of 150 original reference slots. Reused slots are correlated.

## 7. Research decisions

The same common bank API generates all seven primary arrays. Query labels never influence profiles, feature scaling or example selection. Enrollment count variants remain separate.

## 8. Failed experiments

No scoring failures. The synthetic contamination check missed four shifted references. Pytest cache writes were denied.

## 9. Running processes

None for this agent.

## 10. Remaining work

Audit operating-mode and enrollment session annotations. Review common false-alarm and miss results.

## 11. Data restrictions

Use previously seen MIMII development units only. No untouched data. Keep arrays and audio local.

## 12. Tests

Three tests passed for reference warnings, bounded diversity and score isolation. Ruff passed.

## 13. Next model instructions

Run uv run python -m experiments.v42.states and uv run python -m pytest -q ml/tests/test_v42_states.py. Check source and feature fingerprints in experiments/v42/states.json. Rebuild the statewindows.npz cache after any waveform or window code change, as the lookup validates path order only.

## 14. Final completion criteria

Independent review, common evaluation and user release gates remain separate.
