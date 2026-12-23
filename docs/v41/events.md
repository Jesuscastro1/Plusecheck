# V4.1 synthetic DSP controls

Run python -m tools.research.v41_events after installing the workspace. The script reuses V4 injection and playback helpers, existing log-Mel power, normalization and enhancement. Existing reference Welch and nearest-profile methods remain separate from event timing. Inputs are the same five healthy and ten query white-noise backgrounds, six event classes at 0 and +10 dB, 120 mixtures, 180 events. See [V4 controls](../phases/v4-events.md) for units and labels. No phone, human review, real bearings, field noise or customer reliability inference.

## Detection

All configurations used development examples. The combined rule was designed after inspecting the separate controls, so the gain needs fresh validation. Temporal matches use one-to-one greedy overlap of at least .5. Frequency overlap is computed only on matched events. A local average spectrum estimates the band spanning bins with at least 5% of peak power, with FFT length capped at 1024. Wide noise can inflate band coverage. Peak error only covers nominal stationary carriers. Each method produced zero alerts on ten unaltered backgrounds, too little evidence for an operational cutoff.

| Method | Matches / 180 | Predictions | Median ms per 5 s |
|---|---:|---:|---:|
| Earlier V4 log-Mel | 70 | 99 | see V4 report |
| 256 STFT | 100 | 369 | 4.42 |
| 512 STFT | 109 | 237 | 3.99 |
| 1024 STFT | 96 | 154 | 3.69 |
| 2048 STFT | 70 | 130 | 3.78 |
| 4096 STFT | 69 | 130 | 3.88 |
| 8192 STFT | 61 | 82 | 3.62 |
| Energy | 130 | 561 | 2.59 |
| Haar | 130 | 692 | 1.81 |
| Combined | 170 | 185 | 6.73 |

E018 uses quarter-window hops and linear-frequency Hann spectra referenced to expected white-noise power. E022 uses single-level Haar detail energy. E026 uses 4 ms energy, 1 ms hop, 6 ms padding and a 2.5 times healthy mean-square threshold. Fusion joins 1024-point spectral runs within 80 ms, retains spans at least 120 ms long and adds brief energy events outside a 50 ms margin. This exploits the separation between synthetic durations. Combined precision .919, recall .944, F1 .932, temporal overlap .791, band overlap .736, mean absolute onset and offset errors 44.8 and 38.3 ms. All 100 short events matched. The 0 dB broadband injections produced 15 fragments with zero matches across ten mixtures. Costs include localization on the development host. Fusion sums the two control paths and merge step. No production defaults changed.

E019 through E021, E023 and E024 are descriptive probes only. Each +10 dB class has one example in events.json with peak spectral kurtosis, dominant broadband and kurtosis-guided Hilbert modulation frequency, cepstral peak and three-harmonic power fraction. The strongest sub-Nyquist-third bin is a heuristic candidate, not measured shaft speed. E025 is blocked without reliable RPM. No complete kurtogram, continuous wavelet analysis, log-frequency fusion, speed conditioning, new Mel ablation, device effects or annotated mechanical events were tested.

## Playback

E027 compares a Wiener-style observed-power ratio with E028 existing spectral subtraction as inputs to the same smoothing and attenuation. Neither changes detection. The Wiener-style ratio uses observed rather than clean power in the numerator and is a heuristic. Mean component SNR gains by class ranged from .74 to 2.76 dB and 1.70 to 4.64 dB respectively. The fixed mixture mask was reapplied to the isolated sources and linear recombination checked within 1e-5. Median preview time was 46.8 and 59.7 ms respectively. These measurements establish no perceptual benefit. See [machine-readable summary](../../experiments/v41/events.json).

Ruff initially flagged import sorting and a short ambiguous name. Both were corrected. Two targeted tests passed for one-to-one matching, interval fusion and 20 ms coverage.
