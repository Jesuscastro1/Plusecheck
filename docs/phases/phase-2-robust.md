# Gain, noise and latent activity on id_04

This paired exploratory check uses the retrained seed 42 screen checkpoints
and all 108 normal and 100 anomalous test clips per type. The models are
in evaluation mode with frozen training statistics. Clean recording scores
agree with saved mean patch MSE to relative tolerance 0.00002. This legacy
metric includes overlapping patches and edge padding.

Run from the repository root after the screen runs in PowerShell.

~~~powershell
$env:OPENBLAS_NUM_THREADS=1
$env:OMP_NUM_THREADS=1
.venv/Scripts/python.exe tools/research/robust.py
~~~

After DC removal, each clip is evaluated clean, with a factor of 10^0.3
in floating point without clipping, and separately with Gaussian noise
at 10 dB signal-to-noise ratio. Noise is centered and scaled per recording.
A seed derived from each path hash and 42 pairs the noise between models.

| Machine | Screen | Clean AUC | +6 dB AUC | 10 dB SNR AUC |
| --- | --- | ---: | ---: | ---: |
| Fan | V2 | .90204 | .96519 | .93454 |
| Fan | V3.1 | .86593 | .92481 | .91083 |
| Pump | V2 | .25889 | .21111 | .25935 |
| Pump | V3.1 | .21343 | .29667 | .25657 |

Both pump rankings remain inverted under every condition. Gain raises
fan AUC by about .06 in both networks but moves pump performance in
opposite directions. V3.1 shows larger absolute AUC changes under white
noise on both types. This single seed and unit cannot establish robust
superiority. These are sensitivity probes and provide no basis to add
noise, amplify recordings or reverse the score direction at inference.

## Percentage of zero activations by latent channel

The script compares integer counts to all latent sites before rounding.
An asterisk means no activation anywhere on that condition. V3.1 fan
channel 5 under gain retains some positive values despite rounding to 100%.
Inactivity on these clips does not establish permanent channel death.

| Type and model | Condition | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fan V2 | Clean | 99.973 | 0 | 0 | .062 | .006 | .083 | 0 | 0 |
| Fan V2 | Gain | 99.815 | 0 | 0 | .977 | .019 | 6.074 | 0 | 0 |
| Fan V2 | Noise | 99.974 | 0 | 0 | .066 | .004 | .168 | 0 | 0 |
| Fan V3.1 | Clean | 34.671 | 83.035 | 82.376 | 4.993 | 28.941 | 99.349 | 83.185 | 98.055 |
| Fan V3.1 | Gain | 96.935 | 99.178 | 99.876 | 41.995 | 58.359 | 100 | 99.969 | 100* |
| Fan V3.1 | Noise | 67.455 | 95.195 | 93.699 | 13.729 | 55.147 | 99.781 | 96.333 | 99.955 |
| Pump V2 | Clean | 100* | 12.084 | 22.412 | 5.430 | .085 | .101 | 20.586 | 4.566 |
| Pump V2 | Gain | 100* | .654 | 1.652 | .449 | .009 | 2.902 | .962 | .204 |
| Pump V2 | Noise | 100* | 10.764 | 18.583 | 4.937 | .069 | .096 | 18.782 | 3.925 |
| Pump V3.1 | Clean | 52.485 | 22.595 | 8.477 | 31.327 | 1.498 | 7.556 | 48.688 | 66.429 |
| Pump V3.1 | Gain | 83.647 | 21.942 | 7.641 | 63.572 | .693 | 3.736 | 82.834 | 94.399 |
| Pump V3.1 | Noise | 56.770 | 21.104 | 7.161 | 38.891 | 1.468 | 7.089 | 52.849 | 69.755 |

Pump V3.1 has all channels active yet lower clean AUC than V2. Investigate
operating conditions and matched healthy references before attributing
poor discrimination to latent collapse alone. The next stress test should
include real backgrounds and differing gain between enrollment and test.
