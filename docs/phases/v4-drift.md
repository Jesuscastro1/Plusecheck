# Monitoring experiment v4-drift-001

A single synthetic 900–1100 Hz band rises 0.4 dB per scan over observations 11–35. After simulated repair the new normal is +2 dB. All policies receive identical jitter. A separate transient on scan 7 tests new and resolved states. The 3 dB threshold is illustrative only.

| Reference | Rising scans flagged / 25 | Deviation at scan 35 | Post-repair flags / 10 |
|---|---:|---:|---:|
| Original fixed | 18 | 10.06 dB | 0 |
| Every recording updates reference | 0 | 1.97 dB | 4 |
| Verified after repair | 18 | 10.06 dB | 0 |

Blind adaptation absorbed the rising signal and then flagged recovery. Keep the original, record maintenance and require explicit verification before updating. The backend history function identified scan 11 as a possible change against the original under all three policies. This simulation deliberately follows the original continuously across repair to expose persistent cumulative alarms. Production histories group by version. A historical alarm is no evidence of a current fault.

Run .venv/Scripts/python -m tools.research.v4_drift from the project root. The first attempt used a list for keyed checkpoints and failed. Switching to a dictionary resolved it. Ruff and embedded assertions passed, including transient resolution, increasing trend and verified refresh. See experiments/v4/drift.json for seeds, source fingerprints and sampled rolling median, EWMA, slope and CUSUM outputs. This band-level control bypasses raw audio and requires longitudinal field validation. No lifespan estimate is supported.
