# Normalization sensitivity of 64-band spectral neighbors

Global scaling raised exploratory zero-shot macro AUC by 0.0242 over
per-band scaling. Pump 04 remained severely inverted with every method.
With ten enrolled clips, global scaling raised macro AUC by only 0.0007
and reduced partial AUC by 0.0130. Keep per-band scaling as the control.
The evidence does not establish a generally better replacement.

## Fixed protocol

Use the [personal bank experiment](phase-2-personal-folds.md) with exactly
the same 64 source normals, 208 target test recordings per unit, source
or personal bank, five frozen ten-clip draws, time-mean log Mel vector and
mean distance to three Euclidean neighbors. Every fitted statistic uses
only source training frames, including during personalization. All 36
control AUC and partial AUC pairs matched the previous run. No threshold,
variant selection or confirmation data entered these runs.

- Per bin uses source mean and standard deviation in each band.
- Global uses a single source mean and standard deviation. Euclidean ranks
  then depend equally on each raw band, without per-band reweighting.
- Center subtracts one scalar across all frames and bands of each recording
  before fitting per-bin statistics. Subtracting a separate temporal mean
  from every band would collapse this time-mean representation to zero.
- Robust replaces each band's mean and standard deviation with its median
  and 1.4826 times median absolute deviation. Shared shifts cancel in
  Euclidean distances, leaving relative scales as the mechanism.
- RMS normalizes each DC-removed waveform to 0.1 RMS before Mel extraction
  and per-bin fitting. RMS weights high-energy content more heavily than
  subtracting the mean log spectrum. Either approach can discard real
  changes in overall level.

All feature scale denominators are floored at 0.001. Each row below
averages draws within units, then gives equal weight to the six units.
Partial AUC uses sklearn standardization with maximum FPR 0.10.

| Bank | Normalization | Fan 00 | Fan 02 | Fan 04 | Pump 00 | Pump 02 | Pump 04 | Macro AUC | Macro pAUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source | Per bin | .6100 | .6764 | .6722 | .9571 | .9261 | .0835 | .65423 | .68036 |
| Source | Global | .6416 | .7934 | .6244 | .9554 | .9560 | .1000 | .67847 | .68952 |
| Source | Center | .6162 | .5788 | .6240 | .8792 | .9074 | .0588 | .61073 | .60833 |
| Source | Robust | .6071 | .6715 | .7075 | .9636 | .9070 | .0853 | .65701 | .68343 |
| Source | RMS | .6780 | .6989 | .6427 | .8396 | .8691 | .1057 | .63900 | .64654 |
| Personal | Per bin | .6155 | .9711 | .9497 | .9817 | .7706 | .9915 | .88003 | .80198 |
| Personal | Global | .6539 | .9639 | .9091 | .9817 | .7884 | .9875 | .88074 | .78895 |
| Personal | Center | .5985 | .9661 | .8232 | .9089 | .7788 | .9956 | .84517 | .74640 |
| Personal | Robust | .6173 | .9701 | .9519 | .9802 | .7646 | .9934 | .87959 | .80532 |
| Personal | RMS | .7025 | .9661 | .9058 | .9287 | .7701 | .9778 | .87518 | .76942 |

RMS improved personalized fan 00 by 0.0870 but reduced pump 00 by 0.0530.
The zero-shot global gain was concentrated in fan 02. With overlapping
source sets and repeated tests these are descriptive paired differences.
They do not establish effects for neural models or new households.

## Reproduction

Generate personal-folds.csv first. Run from the repository root in
PowerShell to reproduce the [180 comparisons](../../experiments/phase-2/normalization.csv).

~~~powershell
$env:OPENBLAS_NUM_THREADS=1
$env:OMP_NUM_THREADS=1
.venv/Scripts/python.exe tools/research/normalization.py
~~~
