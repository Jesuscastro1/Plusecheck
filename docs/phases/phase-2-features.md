# B1 to B4 source feature audit

From the repository root in PowerShell, run the following commands.

~~~powershell
$env:OPENBLAS_NUM_THREADS=1
$env:OMP_NUM_THREADS=1
.venv/Scripts/python.exe tools/research/features.py
~~~

The id_04 development fold supplies 64 source training normals per type
from id_00 and id_02. Every eighth training clip is a paired stress probe.
Neither target audio nor validation audio contributes to this diagnostic.
Each cost is the wall time per 10 s clip averaged across the source set,
including log Mel extraction and stacking after decoding and DC removal.
Concurrent VM activity limits precision. All geometries use 32-frame
patches with stride 16 and one padded tail when needed.

| Variant | Mel / FFT / hop | Hz per FFT bin | Min bins per filter | Filters with <=2 bins | Frames / patches | Patch ms | Fan / pump CPU ms |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| B1 (V2) | 64 / 1024 / 512 | 15.625 | 3 | 0 | 311 / 19 | 1056 | 4.14 / 4.52 |
| B2 (V2.1) | 128 / 1024 / 512 | 15.625 | 1 | 16 | 311 / 19 | 1056 | 4.54 / 4.82 |
| B3 | 128 / 2048 / 512 | 7.8125 | 3 | 0 | 309 / 19 | 1120 | 12.06 / 12.72 |
| B4 | 128 / 2048 / 256 | 7.8125 | 3 | 0 | 618 / 38 | 624 | 22.00 / 24.10 |

All filters have positive support. Doubling Mel count at fixed FFT left 16
filters reliant on only one or two FFT samples. B3 restores support with
a longer analysis window. B4 doubles patch work and changes temporal context.
The 8-channel reference encoder compresses either input 8-fold, from 2048
to 256 or from 4096 to 512 values.

## Perturbation response

Values are RMS differences between each transformed probe and its original.
Each cell lists half-amplitude gain followed by seeded white noise at nominal
20 dB SNR (separate probes). The default denominator is each source Mel
band's standard deviation. Global uses one standard deviation across the
entire source set. Center subtracts each recording's per-band temporal mean.
RMS corrects the log power offset estimated from waveform standard deviations,
an approximation near the log floor. Robust uses 1.4826 times per-bin MAD.
Center and RMS keep the original training scales to isolate offsets.

| Source | Per bin | Global | Center | RMS | Robust |
| --- | --- | --- | --- | --- | --- |
| Fan B1 | 1.258 / .366 | .596 / .199 | <.001 / .143 | <.001 / .363 | 1.133 / .367 |
| Fan B2 | 1.148 / .392 | .592 / .216 | <.001 / .193 | <.001 / .389 | 1.041 / .370 |
| Fan B3 | 1.276 / .378 | .598 / .206 | <.001 / .144 | <.001 / .374 | 1.157 / .377 |
| Fan B4 | 1.276 / .378 | .598 / .206 | <.001 / .144 | <.001 / .374 | 1.157 / .377 |
| Pump B1 | 1.585 / .151 | .795 / .073 | <.001 / .122 | <.001 / .147 | 1.692 / .164 |
| Pump B2 | 1.392 / .185 | .775 / .096 | <.001 / .161 | <.001 / .182 | 1.468 / .197 |
| Pump B3 | 1.572 / .155 | .796 / .074 | <.001 / .124 | <.001 / .151 | 1.656 / .166 |
| Pump B4 | 1.572 / .155 | .796 / .074 | <.001 / .124 | <.001 / .151 | 1.656 / .166 |

Gain correction and temporal centering remove most gain dependence. Both
can erase meaningful sustained changes. Global scaling changes the units
of the distance, so a smaller number alone cannot establish robustness.
Keep B1 as a low-cost control. Test B3 if fine frequency detail matters.
Feature changes alone cannot establish AUC or localization improvements.
