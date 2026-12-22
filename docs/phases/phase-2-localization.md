# Exploratory localization protocol

Use the same standardized patch inputs and reconstructions for both models.
Square their differences before averaging over valid overlaps. Discard repeated
tail frames. E1–E5 use the mean, maximum, top-three mean, top-five mean and
95th percentile of valid patch MSE. E1 differs from legacy V2 scoring when
padding contributes to legacy scores. E6 averages the overlap-corrected map in
three ascending equal-count Mel groups. E7 averages E1 and E3. E8 averages
positive binwise residual z scores, with a standard deviation floor of 1e-6.
Fit these statistics from disjoint healthy references only.

The time score is the largest positive z across frequency. The frequency score
for each bin is its maximum z over active frames of an interval. A frame
triggers at six or above. Bridge up to two missing frames and rank by peak z.
Include the last FFT window and clip to duration. Report the strongest contiguous
frequency region using the outer edges of the actual triangular Mel filters.
These defaults are exploratory. Correlated bins, multiple comparisons, padding
context and decoder artifacts can create false detections. A z score has no
calibrated probability interpretation.

MIMII recording labels supply no interval truth here. Keep all variants with
their original held-out source. Use the seed, sample rate, kind and SNR to
regenerate fixtures. SNR is background RMS relative to additive RMS within
the annotated window. Save float audio without clipping. Mixed minus original
recovers the injection to float precision. Treat clean and nuisance clips as
negative controls. For one event per positive clip, take the largest temporal
IoU and require at least 0.5 for a match. Additional detections count as false
alarms. No overlap assigns both IoUs zero and onset error equal to clip duration.
Frequency bounds for tones allow a main lobe margin. Sweeps and harmonics use
a frequency envelope. Broadband fixtures use the Nyquist interval. Repetitions
share one envelope, so the metric penalizes individual impulse detections.
Real localization needs independently marked appliance events and nuisance
recordings from multiple devices.

Run `.venv\Scripts\pytest.exe -q -p no:cacheprovider ml/tests/test_localization.py`.
The 12 tests passed. Default pytest cache writes warned of denied access.
Single-file mypy lacked DSP type information. Including packages/pulsecheck-dsp/src
with ml/src/pulsecheck_ml/localization.py passed on 12 files.
