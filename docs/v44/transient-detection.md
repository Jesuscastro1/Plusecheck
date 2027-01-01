# Transient detection

Reproduce with `python -m experiments.v44.events`. See [structured output](../../experiments/v44/events.json), [code](../../experiments/v44/events.py) and [component results](connected-components.md). This is an offline synthetic experiment. No inference of mechanical cause is supported.

## Where V4.3 lost clicks and impulses

The existing 16 kHz analysis uses 1,024-sample periodic Hann frames at 512-sample hops. In the frozen generator there were 32 clicks and eight impulses per split. For each injection we counted overlapping frames and positive evidence against the five original references. Nonzero power verifies numerical availability only. The background itself produces power.

| Stage | Development | Historical evaluation |
|---|---:|---:|
| Overlapping window, nonzero FFT and nonzero Mel | 40 | 40 |
| Positive increase at least 12 dB | 8 | 0 |
| Positive robust z at least 4 | 14 | 7 |
| Positive robust z at least 6 | 1 | 0 |
| Retained positive connected event after support filtering | 0 | 0 |
| Temporal IoU at least .05, then full box match | 0 | 0 |

A 2 dB minimum denominator means the six-unit seed requires at least 12 dB in a band. A brief broadband injection spreads its energy and competes with background inside a 64 ms frame. The historical evaluation fails before connectivity or matching. In development one seed coincided with sufficient *total* weak bins in its frame, but no supported connected event survived. The count of candidate bins alone cannot establish adjacency. The measurements do not isolate window weighting from projection losses.

## Parallel candidate

Centered symmetric padding covers both boundaries. A 128-sample Hann window and 128-point FFT span 8 ms, with a 32-sample hop of 2 ms. The other screens used 256 and 512 samples for both window and FFT (16 and 32 ms) and the same hop. Bin spacing is 125, 62.5 and 31.25 Hz. Overlap improves time sampling without increasing independent frequency resolution.

The CC6 add-on uses root mean power over the upper six of eight equal FFT bands (>2 kHz). Standardize against the query median with scale max(1.4826 MAD, 2% of median, 1e-7). Merge five-unit threshold crossings separated by at most 25 ms, then discard runs over 120 ms. The estimated interval runs from the first crossing through one hop after the last. A full-range box is a broadband proxy, with no peak or recovered source. Changes occupying much of the recording can alter this normalization.

The fixed onset rule is one-to-one assignment maximizing count within 10 ms and minimizing absolute error second. Truth onsets in the burst tests are farther apart than the merge gap. On both historical splits the add-on matched 16/32 click and 4/8 impulse onsets. Historical rectangular matching of the combined predictions yielded 16/32 and 5/8 on evaluation. An onset miss can still meet a loose overlap rule.

## Separate synthetic development screen

Seed 44017 produced 150 two-second clips with varied Gaussian noise plus a carrier. Duration was 1, 5, 10, 20 or 50 ms. Single injections tested start, interior and end placements. Repeated trains used a fixed 243 ms period. The challenge has 105 target onsets.

| Feature | 128 TP / FP | 256 TP / FP | 512 TP / FP |
|---|---:|---:|---:|
| Spectral flux | 95 / 209 | 98 / 326 | 87 / 338 |
| Positive spectral difference | 90 / 86 | 90 / 126 | 84 / 151 |
| RMS | 80 / 60 | 78 / 62 | 17 / 118 |
| Crest factor | 73 / 88 | 80 / 108 | 6 / 183 |
| Peak | 83 / 66 | 82 / 66 | 10 / 134 |
| RMS slope | 74 / 63 | 73 / 60 | 2 / 133 |
| Median band | 90 / 55 | 90 / 54 | 90 / 54 |
| High band | 88 / 58 | 87 / 54 | 85 / 81 |
| Across-bin fourth moment ratio | 0 / 12 | 0 / 12 | 0 / 8 |

The last row measures spectral concentration within a frame. A time-domain ensemble kurtosis estimate per frequency remains untested. The 256 median-band candidate merits a separate confirmation. These screens use a common threshold, which need not suit every statistic.

The 128 high-band detector found 9/9 strong single clicks, 6/6 strong impacts, 60/60 repeated pulses, 13/15 trials with a concurrent or nearby tone, and 0/15 weak pulses. Mean matched onset error was 0.568 ms. Repetition presence was classified correctly in all 150 simple cases. It raised 15 events apiece on synthetic door, interference and clipping controls, eight on handling, zero on dropout and zero on clean background. The other five extras occurred in tone trials. These proxies are not recordings of actual environments. No speech dataset was used. Additional validation needs real nuisance audio, varied periods and levels, and independent annotations before promotion.
