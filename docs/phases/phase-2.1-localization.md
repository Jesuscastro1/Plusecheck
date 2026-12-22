# Phase 2.1 localization by matched development fold

Only completed p99 event files enter this snapshot. The CSV breaks recall down by
event type, duration, in-band dB interval and their intersections. The analysis
uses the same 64-bin in-band strata for every model. Rows below 0 dB stay
separate from the main recall and F1. Aggregate counts repeat each background
across fixtures and training seeds. They are not independent trials.

| Model | Runs | Hits / eligible | Recall | MAD recall on same folds | 64 ms recall | 256 ms | 1024 ms | Below floor | Clean FA/min | F1 | Band IoU | In-band mass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source MAD | 6 | 50 / 494 | 0.101 | 0.101 | 0.105 | 0.106 | 0.094 | 0.005 | 0.500 | 0.155 | 0.052 | 0.263 |
| B4 | 18 | 29 / 1482 | 0.020 | 0.101 | 0.007 | 0.047 | 0.004 | 0.005 | 0.542 | 0.028 | 0.018 | 0.339 |
| C5 | 18 | 39 / 1482 | 0.026 | 0.101 | 0.037 | 0.033 | 0.011 | 0.005 | 0.083 | 0.046 | 0.014 | 0.391 |
| C6 | 18 | 72 / 1482 | 0.049 | 0.101 | 0.082 | 0.055 | 0.017 | 0.003 | 0.000 | 0.084 | 0.024 | 0.477 |
| Cut64 | 18 | 150 / 1482 | 0.101 | 0.101 | 0.184 | 0.116 | 0.022 | 0.007 | 0.375 | 0.145 | 0.053 | 0.484 |
| D1 | 18 | 44 / 1482 | 0.030 | 0.101 | 0.058 | 0.033 | 0.004 | 0.002 | 0.042 | 0.054 | 0.012 | 0.419 |
| D6 | 18 | 48 / 1482 | 0.032 | 0.101 | 0.063 | 0.029 | 0.011 | 0.004 | 0.125 | 0.057 | 0.014 | 0.392 |
| D7 | 18 | 51 / 1482 | 0.034 | 0.101 | 0.058 | 0.037 | 0.013 | 0.002 | 0.000 | 0.061 | 0.014 | 0.442 |
| DN1 | 18 | 291 / 1482 | 0.196 | 0.101 | 0.205 | 0.204 | 0.182 | 0.009 | 4.125 | 0.178 | 0.092 | 0.521 |
| DN2 | 18 | 153 / 1482 | 0.103 | 0.101 | 0.112 | 0.104 | 0.096 | 0.000 | 0.500 | 0.159 | 0.045 | 0.507 |
| DN3-11 | 18 | 304 / 1482 | 0.205 | 0.101 | 0.238 | 0.208 | 0.177 | 0.008 | 1.917 | 0.237 | 0.093 | 0.534 |
| DN3-32 | 18 | 228 / 1482 | 0.154 | 0.101 | 0.152 | 0.165 | 0.145 | 0.010 | 0.667 | 0.227 | 0.071 | 0.541 |
| DN4-16 | 18 | 337 / 1482 | 0.227 | 0.101 | 0.270 | 0.224 | 0.197 | 0.003 | 1.208 | 0.280 | 0.103 | 0.551 |
| DN4-32 | 18 | 336 / 1482 | 0.227 | 0.101 | 0.270 | 0.214 | 0.204 | 0.002 | 1.292 | 0.276 | 0.105 | 0.560 |
| DN4-4 | 18 | 307 / 1482 | 0.207 | 0.101 | 0.221 | 0.204 | 0.199 | 0.004 | 4.833 | 0.178 | 0.095 | 0.524 |
| DN5-16 | 18 | 198 / 1482 | 0.134 | 0.101 | 0.152 | 0.143 | 0.110 | 0.005 | 0.458 | 0.203 | 0.060 | 0.554 |
| DN5-32 | 18 | 216 / 1482 | 0.146 | 0.101 | 0.182 | 0.171 | 0.094 | 0.005 | 0.667 | 0.210 | 0.068 | 0.561 |
| DN5-8 | 18 | 162 / 1482 | 0.109 | 0.101 | 0.124 | 0.112 | 0.096 | 0.004 | 0.417 | 0.172 | 0.052 | 0.536 |
| DN6-layer | 18 | 312 / 1482 | 0.211 | 0.101 | 0.224 | 0.210 | 0.201 | 0.004 | 2.250 | 0.237 | 0.094 | 0.517 |
| DN6-none | 18 | 304 / 1482 | 0.205 | 0.101 | 0.245 | 0.194 | 0.184 | 0.003 | 0.792 | 0.275 | 0.093 | 0.556 |
| Drop | 18 | 46 / 1482 | 0.031 | 0.101 | 0.072 | 0.025 | 0.004 | 0.002 | 0.125 | 0.054 | 0.016 | 0.406 |
| FFT2048 | 18 | 73 / 1482 | 0.049 | 0.101 | 0.037 | 0.086 | 0.024 | 0.007 | 0.208 | 0.074 | 0.037 | 0.425 |
| Hz50 | 18 | 27 / 1482 | 0.018 | 0.101 | 0.035 | 0.022 | 0.002 | 0.003 | 0.417 | 0.031 | 0.008 | 0.393 |
| P3 | 18 | 128 / 1482 | 0.086 | 0.101 | 0.103 | 0.082 | 0.077 | 0.004 | 0.042 | 0.145 | 0.040 | 0.551 |
| P4 | 18 | 134 / 1482 | 0.090 | 0.101 | 0.105 | 0.088 | 0.081 | 0.004 | 0.125 | 0.151 | 0.038 | 0.549 |
| P5 | 18 | 131 / 1482 | 0.088 | 0.101 | 0.110 | 0.080 | 0.079 | 0.003 | 0.125 | 0.147 | 0.039 | 0.550 |
| P6 | 18 | 122 / 1482 | 0.082 | 0.101 | 0.089 | 0.078 | 0.081 | 0.002 | 0.000 | 0.141 | 0.035 | 0.548 |
| Raw128 | 18 | 14 / 1482 | 0.009 | 0.101 | 0.019 | 0.012 | 0.000 | 0.001 | 0.083 | 0.018 | 0.006 | 0.392 |
| Slim | 18 | 299 / 1482 | 0.202 | 0.101 | 0.233 | 0.200 | 0.179 | 0.002 | 2.750 | 0.208 | 0.090 | 0.538 |
| V2.1 | 18 | 44 / 1482 | 0.030 | 0.101 | 0.063 | 0.025 | 0.007 | 0.004 | 0.125 | 0.052 | 0.014 | 0.417 |
| V2.2 | 18 | 95 / 1482 | 0.064 | 0.101 | 0.082 | 0.071 | 0.044 | 0.004 | 0.083 | 0.108 | 0.031 | 0.478 |
| V2 | 18 | 136 / 1482 | 0.092 | 0.101 | 0.184 | 0.092 | 0.018 | 0.007 | 0.375 | 0.138 | 0.046 | 0.478 |
| V3.0 | 18 | 31 / 1482 | 0.021 | 0.101 | 0.037 | 0.022 | 0.007 | 0.030 | 0.167 | 0.036 | 0.011 | 0.372 |
| V3.1 | 18 | 43 / 1482 | 0.029 | 0.101 | 0.054 | 0.029 | 0.009 | 0.004 | 0.042 | 0.051 | 0.015 | 0.415 |
| V3.2 | 18 | 63 / 1482 | 0.043 | 0.101 | 0.075 | 0.047 | 0.013 | 0.003 | 0.083 | 0.072 | 0.018 | 0.471 |
| V3.3 | 18 | 78 / 1482 | 0.053 | 0.101 | 0.082 | 0.049 | 0.033 | 0.004 | 0.083 | 0.091 | 0.023 | 0.467 |
| V3.4 | 18 | 39 / 1482 | 0.026 | 0.101 | 0.051 | 0.029 | 0.004 | 0.002 | 0.042 | 0.048 | 0.012 | 0.400 |
| V3.5 | 18 | 39 / 1482 | 0.026 | 0.101 | 0.042 | 0.033 | 0.007 | 0.002 | 0.083 | 0.047 | 0.012 | 0.404 |

All matched thresholds use 192 validation normals after holding out
24 proxy clips. The separate diagnostic sweep used all 216 normals.
The fixed source MAD reference appears once per fold. Each model's adjacent
control repeats that fold for every available seed. F1 includes spurious
events on clean and hum controls. Band IoU uses the temporally closest
prediction by maximum IoU, assigning zero when no interval overlaps.
In-band mass is the fraction of squared heat inside annotated filter
support over touching frames for tones and sweeps. Smaller fractions
indicate more off-band energy. Different Mel grids affect support.

DN1 minus V2 on 18 paired runs
- 64 ms recall changed by +0.0210.
- all mean frequency iou changed by +0.0454.
- all narrow mass changed by +0.0435.

DN1 minus DN3-32 on 18 paired runs
- 64 ms recall changed by +0.0536.
- all mean frequency iou changed by +0.0212.
- all narrow mass changed by -0.0197.


See [event corrections](phase-2.1-events.md) and the [strata CSV](../../experiments/phase-2.1/localization.csv).
Regenerate with `uv run python tools/research/localization21.py` after each new batch.
