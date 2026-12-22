# Exploratory playback evaluation

Use pulsecheck_dsp.enhancement with mono float32 at the feature sample rate.
Keep the raw recording separately. Call enhance(audio, heatmap, config) with
nonnegative Mel-by-frame evidence excluding padded patch frames. Call segment
on the original and enhanced versions with identical times and context, then
matched_pair on the two clips. Label these Original (level matched) and
Enhanced (level matched). Always offer the raw original. Matching uses RMS,
which approximates level but does not establish perceptual equivalence.

Column-normalized Mel filters distribute peak-scaled evidence to FFT bins.
A three-point triangular smoother in each dimension limits sharp transitions.
The real gain is 1 - 0.9 * strength * (1 - smoothed evidence). It attenuates
background without synthesizing phase. Extra Hann windows preserve boundary
coverage and unscored samples. Uniform maps leave the spectrum unchanged.
Supported hops are at most half a window. Peak limiting uses whole-clip
scaling. No reference subtraction or hard bandpass is applied. A mask can
emphasize sensor noise or model errors, and changing gain can cause audible
modulation. Listening cannot establish a mechanical diagnosis.

## Controlled evidence

Run .venv/Scripts/python.exe -m pytest -qs packages/pulsecheck-dsp/tests/test_enhancement.py.
Seven cases passed locally with pytest caching disabled (one cache_dir warning).
The initial Ruff import ordering warning was fixed. Strict mypy passed on the module.
Equal 1 and 3 kHz tones with a supplied 1 kHz region gave the following output
FFT amplitude ratios in dB for both 64 and 128 Mel bins.

| Strength | 1 kHz relative to 3 kHz |
| --- | ---: |
| 0 | 0.00 |
| 0.65 | 7.16 |
| 1 | 17.33 |

The synthetic mask tests selectivity independently of both models.
Round-trip absolute error was within 1e-6 for bounded random signals,
including one-sample and incomplete-window inputs. Other checks cover
silence, invalid masks, peak bounds, matching, fades and input preservation.
These results do not establish listener benefit or a model preference.
Compare both models on identical clips with blinded A/B order, include
unmodified controls and record artifacts separately from audibility.
PCM WAV is the intended browser interchange format. Browser playback,
device latency and human judgments remain unverified.
