# V4 exploratory enrollment sweep 002

The median profile distance scored higher than the prototype on each of
ten matched development comparisons. None met all engineering targets.
Keep the original five ten-second references for the prototype. Investigate
the median distance independently before changing the customer score.

## Method

Set `$env:OPENBLAS_NUM_THREADS=1` and run
`uv run python -m experiments.v4.sweep` from the root. This is a secondary
analysis of the same six MIMII development machines. It leaves the primary
[protocol](v4-validation.md) intact. The first five seconds or full ten
seconds were used for both queries and references, so duration effects
combine both changes. References use nested prefixes of the five frozen
draws. The alternative takes a time median per mel band in each recording,
then a median across healthy profiles, and averages absolute differences
from that profile in dB across bands. Both methods share quality checks.

## Results

Each row compares the same queries and accepted draws across both methods.
Sensitivity uses a separate global cutoff per method and condition fitted
on development data for at most 5% macro false positives.

| Seconds | Clips | Complete draws | V4 AUC | Median AUC | Median worst AUC | Median sensitivity |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 1 | 5 | .7421 | .8278 | .6289 | 39.07% |
| 5 | 3 | 4 | .7939 | .8772 | .6239 | 47.08% |
| 5 | 5 | 4 | .7973 | .8807 | .6498 | 48.71% |
| 5 | 10 | 5 | .8028 | .8867 | .6780 | 53.40% |
| 5 | 15 | 5 | .8024 | .8884 | .6750 | 52.87% |
| 10 | 1 | 5 | .7393 | .8369 | .6287 | 40.93% |
| 10 | 3 | 4 | .7921 | .8812 | .6237 | 48.75% |
| 10 | 5 | 5 | .7921 | .8820 | .6453 | 47.63% |
| 10 | 10 | 5 | .8022 | .8884 | .6708 | 54.87% |
| 10 | 15 | 4 | .8025 | .8922 | .6860 | 54.75% |

Four of 300 reference banks triggered re-enrollment. For each failure the
entire draw was excluded across machines for that condition. All attempted
query scores passed the quality filter. Different draw subsets limit direct
cross-row comparisons. At five ten-second references median distance reached
.8466 AUC for fans and .9173 for pumps. The V4 macro metrics reproduced
[the primary run](v4-development.md) exactly. Doubling enrollment to ten
ten-second clips only raised median AUC by .0064, with missed detections
still above 45%. Fifteen and thirty second recordings require longer source
sessions. No independent confirmation data were consumed.

See the [registry](../../experiments/v4/sweep.json) for per-unit results,
intervals, draw ranges, rejections, base commit and file hashes.
