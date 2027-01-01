# Development screen of pooling and time-frequency resolution

Run python -m experiments.v43.pooling to reproduce
[the measurements](../../experiments/v43/pooling.json). Experiment
v43-pooling-development used the synthetic development manifest in
[localization](localization.md), seed 430119. The JSON includes the source hash,
base revision, waveform digest and elapsed time. No evaluation clips were used.

The hypothesis was that shorter pooling or alternative scales would prevent
brief changes disappearing in a global average. Compare each 36-clip duration
group against the same 40 negative controls using pairwise ranking AUC with
half credit for ties. Each recording contributes once, including multiple
simultaneous tones. Higher scores predict inserted events. Negative controls
include severe nuisance changes, so an absolute-change score can rank below
chance without a label inversion. This is an exploratory event-versus-nuisance
test and does not measure machine-fault AUC.

| Periodic Hann FFT | Bin spacing Hz | Window ms | Hop ms | Linear short/long AUC | 64 Mel short/long AUC | 128 Mel short/long AUC |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 256 | 62.5 | 16 | 8 | .1771/.2819 | omitted | omitted |
| 512 | 31.25 | 32 | 16 | .1604/.2653 | .1861/.3167 | omitted |
| 1024 | 15.625 | 64 | 32 | .1806/.2965 | .1931/.3236 | .1778/.3208 |
| 2048 | 7.8125 | 128 | 64 | .2104/.3201 | .1854/.3208 | .2069/.3382 |

Frequency spacing is sample rate divided by FFT length. A periodic Hann
main lobe spans roughly four bins between the first nulls. More Mel filters
cannot resolve missing Fourier information. For a bin-centered sine with
amplitude A, positive-frequency DFT magnitude is A*N/4 away from DC and
Nyquist. Power uses 10 log10. Doubling amplitude adds 6.0206 dB. Tests verify
this at 1 kHz across the four lengths. Use unnormalized DFT power only within
the same configuration. Recompute reference centers and scales at each length.
A 1e-10 power floor stabilizes log conversion. The control uses top 5% of
absolute deviations divided by max(1.4826 MAD, 2) per band.

| 1024/64 Mel pooling or scale | Short AUC | Long AUC |
| --- | ---: | ---: |
| Top 0.1% | .2632 | .4451 |
| Top 0.5% | .1931 | .4653 |
| Top 1% | .1917 | .3806 |
| Top 2% | .1931 | .3472 |
| Top 5% | .1931 | .3236 |
| Top 10% | .1847 | .3285 |
| Top three frame maxima | .2632 | .4507 |
| LogMeanExp | .2819 | .4208 |
| Maximum component integral | .1486 | .2528 |
| Sum of duration times peak | .1583 | .2653 |
| Sum of repeated peaks | .5000 | .5000 |
| Maximum positive | .6285 | .6563 |
| Maximum negative | .4160 | .4681 |
| IQR scale | .1924 | .3236 |
| Trim 10% per tail and use IQR | .1931 | .3236 |
| Signed distance outside healthy central 90% | .1868 | .3146 |
| Shrunk Mahalanobis | .2007 | .3944 |

Shrink the frame covariance halfway toward its diagonal and add 4 dB squared
on the diagonal. Correlated frames from five references do not establish
independent covariance support. No full unregularized inverse was used.

The same FFT cache provided crest factor, flatness, positive spectral flux,
per-bin power kurtosis and first-three-harmonic energy sums. Welch uses 1024
samples with half overlap. The Hilbert envelope and periodicity ratio use a
five-second transform with 0.2 Hz spacing. The latter compares peak with mean
over 1 to 20 Hz. Power kurtosis reached .8139/.7201 and crest .5903/.5819.
Kurtosis here is Pearson kurtosis across frame power, not an unbiased spectral
kurtosis estimator. The generic minimum scale of two is heuristic for unitless
kurtosis. Full single-feature results are in the JSON.

Reject a default pooling or resolution switch. Shorter pooling improved some
metrics but absolute changes still favored nuisance controls. Positive-only
pooling cannot detect missing sounds. Power kurtosis deserves a preregistered
transient study on new examples. Selecting the best among many descriptors
is optimistic, and independent validation remains outstanding.
