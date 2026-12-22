# Sustained band energy control

**Performance regression.** Fixed pooling reduced event F1 from .199 to
.128 and mean time-frequency concentration from 11.94% to 10.95%.
The largest drop was for short, loud events. Retain the unsmoothed control
for research. Neither detector meets the localization targets.

## Reproduction

From the project root with the crossed manifest present, run

```powershell
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
.venv\Scripts\python.exe tools/research/sustained.py
```

Ruff passed. The script verified the original spectral peak, injected bounds
and raw event metrics on all 464 regenerated fixtures before writing
experiments/phase-2/sustained.csv. Columns prefixed raw_ preserve paired
measurements. See [crossed design](phase-2-crossed.md) for the original study.

The sole candidate, fixed before this run, takes the root mean square of
positive robust spectral z over three Mel bins and five frames with reflected
edges. The five analysis windows span 192 ms. The event extractor still
reports the underlying central FFT windows. In each inspected id_04 family
the first 10 draw-0 healthy clips fit the spectral center and scale.
The other 40 independently set a strict cutoff at the 39th smallest pooled
clip maximum. No evaluation clip set a threshold. Event matching requires
temporal IoU of at least .50. Concentration measures the share of total
squared heat inside the injection rectangle, counting any overlapping FFT
window and Mel filter support. Values are averaged over positive clips.
Wide or long rectangles capture more background by construction.

## Paired results

Each row contains 48 positives. The ratio is active background to injection
RMS in dB. Controls enter the overall and machine summaries only.

| ms | dB | Peak F1 | Pooled F1 | Peak concentration | Pooled concentration |
|---:|---:|---:|---:|---:|---:|
| 64 | 0 | .500 | .061 | 8.06% | 6.29% |
| 64 | 10 | .000 | .000 | 2.19% | 1.82% |
| 64 | 20 | .000 | .000 | 0.68% | 0.65% |
| 256 | 0 | .500 | .400 | 19.71% | 18.15% |
| 256 | 10 | .000 | .000 | 6.70% | 6.30% |
| 256 | 20 | .000 | .000 | 1.91% | 1.87% |
| 1024 | 0 | .438 | .440 | 41.97% | 38.66% |
| 1024 | 10 | .000 | .000 | 19.29% | 18.05% |
| 1024 | 20 | .000 | .000 | 6.94% | 6.77% |

| Background | Peak F1 | Pooled F1 | Peak FP | Pooled FP | Peak concentration | Pooled concentration |
|---|---:|---:|---:|---:|---:|---:|
| Fan | .290 | .165 | 32 | 62 | 15.38% | 14.12% |
| Pump | .123 | .095 | 105 | 105 | 8.50% | 7.78% |

Matches fell from 63 to 41 of 432. Median temporal and frequency IoU
remained zero. Clean and 60 Hz nuisance controls each rose from four
to five false alarms over 160 seconds (1.5 to 1.875 per minute).
These two conditions share backgrounds. Pooling can dilute narrow events
and spread heat beyond their boundaries. The small increase in long,
loud event F1 is inconclusive. Prior screen findings motivated this
single comparison on the same 16 source recordings. It supplies no
independent confirmation or evidence of real fault sensitivity.
