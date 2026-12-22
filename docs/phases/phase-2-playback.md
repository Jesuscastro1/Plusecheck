# Playback and artifact comparison

**Personalized power subtraction is promising but inconclusive.** It improved
the target-to-background ratio for about two thirds of injected clips.
Some transformed targets extended outside their true time bounds. Keep
the original recording available and enhancement optional. Human audibility
and artifact acceptability remain untested.

## Replay

After the seed 42 screening runs, use PowerShell from the project root.

```powershell
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
.venv\Scripts\python.exe tools/research/playback.py
.venv\Scripts\python.exe tools/research/playback_check.py
.venv\Scripts\pytest.exe -q -p no:cacheprovider packages/pulsecheck-dsp/tests/test_playback.py
```

Each of the 60 ignored ml/artifacts/playback folders contains the clean,
injection and combined float WAVs, truth.json and seven matched PCM16 WAVs.
For example, in fan-1-tone, compare matched-original.wav with
matched-enhanced-V2-subtract.wav. Local fan-tone.png and pump-tone.png compare
all methods at identical spectral scales. These 16 kHz mono PCM files are
intended for browser playback. No browser or physical device test was run.

## Controlled methods

Use the same id_04 sources, seeds and SNR as listen.py, excluding unannotated
real anomalies. For each family three normal sources each supply eight injected
positives, one clean control and one 60 Hz nuisance. The model masks use
source validation statistics. The bandpass centers a fixed raised cosine
across five Mel bins around the largest residual z, constant over time.
The third method subtracts the per-bin healthy power estimate (exponentiated
median log power) and takes the square root of the remaining power fraction.
It uses the first ten healthy draw-0 enrollment clips, disjoint from the tests.
This third method requires no network. The model column identifies 64 versus
128 Mel features for subtraction. Its extra healthy data confounds direct
method comparisons.

All three masks feed the existing smoothed complex STFT synthesis at strength
.65, including normalization by mask peak and off-region attenuation.
The design keeps the same mask for the mixture and both known stems. Common
input headroom avoids independent peak limiting. The code checks that the
filtered stems sum to the transformed mixture. No event boundaries inform
filter design. All effects include the whole recording.

## Measurements

Medians in dB over 48 positives before playback matching. Gain is change
in target-to-background ratio. Target and background columns are level changes.
Target SDR compares target energy to energy of its change. Output SDR
compares target energy to squared error of the entire output against target.
The original output SDR median was −18.79 dB. Simple attenuation can improve
this last metric. Spill is the **worst** fraction of transformed target energy
outside its annotated interval in dB. A value closer to zero means more spill.

| Features | Method | Gain | Improved | Target | Background | Target SDR | Output SDR | Worst spill |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| V2 | Mask | −0.18 | 22/48 | −6.85 | −6.76 | 5.23 | −12.68 | −30.32 |
| V2 | Bandpass | −0.31 | 19/48 | −7.05 | −6.45 | 4.85 | −12.48 | −18.39 |
| V2 | Subtraction | +0.75 | 33/48 | −1.52 | −2.50 | 13.28 | −17.62 | −17.39 |
| V3.1 | Mask | −0.23 | 18/48 | −6.57 | −6.58 | 5.43 | −14.29 | −28.12 |
| V3.1 | Bandpass | −0.20 | 21/48 | −7.08 | −7.11 | 4.85 | −14.88 | −18.05 |
| V3.1 | Subtraction | +0.62 | 32/48 | −1.47 | −2.38 | 13.19 | −17.65 | −16.21 |

All 360 transformations had zero clipped samples. Saved WAV readback verified
60 stem sums, seven tracks per set, maximum within-set RMS spread below
0.00007 dB and peak magnitude 0.950013 or lower. This matches RMS, which
does not guarantee equal perceived loudness. Three focused tests passed,
including silence, impulse alignment, distant ringing and bypass checks.
Disabling pytest caching produced a cache_dir configuration warning.
Ruff and DSP mypy passed. Raw metrics are in experiments/phase-2/playback.csv.

Six shared source recordings limit inference. Repeat with blinded listening
on additional assets and matched healthy exposure before adopting a playback
default. A conspicuous enhanced sound can reflect filtering or ambient noise.
