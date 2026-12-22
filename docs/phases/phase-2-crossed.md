# Crossed spectral localization sensitivity

Healthy spectral references performed well at recording level, yet peak
reconstruction events remained unreliable. Test whether a model-free positive
log-power excursion can localize events when duration and level vary independently.

From the project root run the following in the existing ML environment.

```powershell
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
.venv\Scripts\python.exe tools/research/crossed.py
```

The script writes experiments/phase-2/crossed.csv. It uses only development
fan and pump id_04, the hash-checked attempt4 manifest, draw 0 and no GPU.
Ruff passed. The run verified all 464 rows and active-window SNR to 0.001 dB.

## Protocol fixed before scoring

- Per family fit median and 1.4826 times median absolute deviation in each
  of 64 log Mel bins across frames from enrollment ranks 0–9. Floor the
  scale at 0.001. Retain positive standardized excess.
- On disjoint ranks 10–49 compute each recording's highest excess across
  time and frequency. Use strict exceedance of the 39th smallest of 40
  peaks, the split-conformal 95% cutoff. Its nominal coverage requires
  exchangeable clean recordings. It does not guarantee an event rate.
- Use normal target-test indices 3–10 in file order, skipping the first
  three sources used by listen.py. Seeds 4200–4207 fix the onset and
  fundamental per source. Inject tones, 1.5 kHz upward sweeps and white
  noise bursts with 10 ms ramps. Cross duration with background RMS divided
  by injection RMS in dB over the active segment. At 20 dB the injection
  RMS is one tenth of background. Include one unchanged clip and one 60 Hz
  hum at 10 dB for 1.024 seconds per source as negative controls.
- Apply the shared event extractor and require temporal IoU of at least
  .50. The frequency bounds of each tone or sweep include a nominal
  two-cycle margin on either side. No overlap contributes zero to both
  IoU medians. No model or cutoff was selected using these test scores.

## Results

Each cell shows event F1 on 48 injected clips, excluding negative controls.

| Duration | 0 dB | 10 dB | 20 dB |
|---|---:|---:|---:|
| 64 ms | .500 | .000 | .000 |
| 256 ms | .500 | .000 | .000 |
| 1024 ms | .438 | .000 | .000 |

Including controls, the detector produced 63 matches, 137 false positives
and 369 misses. Overall F1 was .199, fan .290 and pump .123. Both median
temporal and frequency IoU were zero. Each negative-control condition had
four false alarms in 160 seconds (1.5 per minute). The highest cell median
temporal IoU was .364 at 256 ms and 0 dB. No duration rescued quieter events.

These results miss both research targets. A single peak threshold can be
dominated by isolated background extremes. Next compare sustained local band
energy against the peak rule with independent calibration on more machines.
The 464 rows reuse just 16 underlying clips. Hum and clean controls share
the same backgrounds. No population inference or mechanical fault claims
follow. The earlier neural event screen used different clips and injection
shapes, so numerical differences cannot establish an architecture ranking.
