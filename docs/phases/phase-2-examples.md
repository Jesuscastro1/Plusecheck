# Paired V2 and V3.1 examples

After the seed 42 screen and recording audit, run in PowerShell from the repository root.

```powershell
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
.venv\Scripts\python.exe tools/research/examples.py
```

Open the ignored local manifest `ml/artifacts/examples/index.json`.
The paths resolve relative to its folder. For example, compare
`pump/false-positive/V2` with `pump/false-positive/V3.1`.
Each folder contains event_metadata.json with source path relative to
ml/data/raw/mimii, checkpoint path relative to the repository, individual
file hashes and separate recording and event thresholds. All 28 metadata
records and 220 linked WAV/PNG artifacts passed readback and hash checks.
A first byte comparison failed because float WAV headers can differ at
the PEAK timestamp. Comparing the decoded samples verified exact paired
audio equality. The script keeps separate file hashes. Ruff passed.

- original.wav preserves input samples. Use matched_original.wav for
  equal-RMS comparison with enhanced_anomaly.wav (mask strength .65),
  frequency_focused.wav (soft peak band) and boosted.wav (.90 mask).
  Matching is within each model group. Enhancement changes the relative
  emphasis by attenuation. Neither filtering nor a score identifies a fault.
- anomaly_segment.wav and enhanced_segment.wav exist only for the top
  detected event, with 250 ms context and 5 ms fades. Only 12 of the 28
  groups triggered at least one interval.
- residual_heatmap.png shows input, reconstruction, squared residual and
  calibrated z map with event boxes. anomaly_timeline.png shows the waveform,
  time scores, threshold, highlighted intervals and peak scores by frequency.

## Sample selection and observed errors

For each family take the first sorted available healthy and abnormal clips
from a seen training unit (id_00) and an unseen development unit (id_04),
excluding all actual training and validation recordings. Select additional
distinct id_04 examples by archived V2 recording error and replay the same
inputs on V3.1. Recording MSE includes padded tails exactly as in the audit.
The strict thresholds are the higher 95th percentile of validation MSE.
Event extraction uses its own threshold from healthy validation peak z.

| Family | V2 cutoff | V2 false positive | V2 false negative | V3.1 cutoff | V3.1 score on FP | V3.1 score on FN |
|---|---:|---:|---:|---:|---:|---:|
| Fan | .42018 | .42672 | .41195 | .45051 | .49871 | .47729 |
| Pump | .76928 | 1.18339 | .66862 | .71237 | 1.25773 | .74543 |

V3.1 flagged both examples in each family. V2 produced no intervals for
either selected fan error. V2 flagged one interval for the pump false
positive and none for the false negative. A real recording label cannot
verify individual regions.

For a known event, inject a tone at 10 dB background-to-injection ratio
with seed 43 into the selected unseen normal from each family. Both models
missed both events at temporal IoU .50. The pump V2 map had 25 detections
before injection and 26 after, with best temporal IoU .047 and zero
frequency IoU. These highlights can emphasize background instead of the
known change. This selected gallery illustrates failure modes and supplies
no independent estimate of performance or listener preference.
