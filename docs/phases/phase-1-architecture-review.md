# Phase 1 — architecture review: possible causes of low scores

Written 2026-12-17, after the user chose gate option (c): the AUC must be above 0.5 on the
held-out unit `id_06`. Attempt 2 scores 0.34 (fan) and 0.36 (pump) there, while the
seen units reach 0.61–0.86. Each item below is a hypothesis with a cheap test. None of them
has been tested yet.

## 1. Pipeline from WAV file to score

```
WAV (MIMII, 16 kHz, 8 channels, 10 s)
 └─ load_wav            keep channel 0 only (DCASE protocol)          dsp/io.py
 └─ to_target_sr        16 kHz → 16 kHz (no-op for MIMII)             dsp/resample.py
 └─ normalize           subtract the DC offset; fixed gain 0 dB, so NO level normalization  dsp/normalize.py
 └─ log_mel             n_fft 1024, hop 512, Hann window, center=False,
                        64 Mel bins from 20 Hz to 8 kHz, ln(power + 1e-10)  → 64 × 311     dsp/melspec.py
 └─ Standardization     per Mel bin: (x − μ_bin) / σ_bin, μ/σ fitted on
                        the training normals of all training units pooled              ml/data/dataset.py
 └─ patches             32-frame windows, hop 16 → 19 patches, the last one
                        filled out by repeating its edge frames                     dsp/windows.py
 └─ ConvAutoencoder     input 1 × 64 × 32                              ml/models/conv_ae.py
 └─ score               mean over all patches and pixels of (x̂ − x)²   ml/training/train.py
```

### Model: Attempt 2, channels (32, 64, 8), 65,001 parameters

```
Input           1 × 64 × 32
Conv 3×3 s2     32 × 32 × 16  + ReLU
Conv 3×3 s2     64 × 16 ×  8  + ReLU
Conv 3×3 s2      8 ×  8 ×  4  + ReLU     ← bottleneck: 256 values (8× compression)
ConvT 4×4 s2    64 × 16 ×  8  + ReLU
ConvT 4×4 s2    32 × 32 × 16  + ReLU
ConvT 4×4 s2     1 × 64 × 32  (linear output)
```

Training: Adam, learning rate 1e-3, batch 64, patch-level MSE loss, early stopping on the
validation normals' loss (patience 10, cap 100). There is one shared model per machine
type, trained on id_00 and id_02, with no machine-ID input.

### Core code (verbatim)

```python
# ml/src/pulsecheck_ml/models/conv_ae.py
widths = [1, *channels]
for inner, outer in zip(widths, widths[1:]):
    encoder += [nn.Conv2d(inner, outer, 3, stride=2, padding=1), nn.ReLU()]
reverse = widths[::-1]
for inner, outer in zip(reverse, reverse[1:]):
    decoder += [nn.ConvTranspose2d(inner, outer, 4, stride=2, padding=1), nn.ReLU()]
self.decoder = nn.Sequential(*decoder[:-1])  # linear output layer

# packages/pulsecheck-dsp/src/pulsecheck_dsp/melspec.py
frames = sliding_window_view(audio, n_fft)[::hop]
power = np.abs(np.fft.rfft(frames * hann, axis=-1)) ** 2
return np.log(mel_filterbank(config) @ power.T + 1e-10)

# ml/src/pulsecheck_ml/data/dataset.py  (Standardization.apply)
(features - mean[:, None]) / std[:, None]  # per-bin, fit on train normals only

# ml/src/pulsecheck_ml/training/train.py  (score_recording)
values, _ = patches(stats.apply(features_from_wav(path, cfg)), 32, 16)
return float((model(batch) - batch).square().mean())  # mean over all patches
```

Full sources: `ml/src/pulsecheck_ml/{models,training,data,evaluation}/` and
`packages/pulsecheck-dsp/src/pulsecheck_dsp/`. Configs: `ml/configs/features.yaml`,
`ml/configs/ae_wide_gpu.yaml`.

## 2. Findings, most likely first

**No correctness bugs were found** in the parts that compute scores. The split audit,
hash checks, re-scoring drift (≤ 2.8e-7), training-only normalization and same-seed
reproducibility all checked out earlier. What follows are design choices that plausibly
explain the scores.

| # | Suspect | Why it would hurt, especially on `id_06` | Cheap test |
| --- | --- | --- | --- |
| F1 | **The score measures how unfamiliar a unit is, not how faulty it is** (structural) | The AE learns id_00 and id_02 only. id_06's *normal* clips are the most unfamiliar audio in the test set (highest median error, finding C2), so they outrank its anomalies. Any unconditioned reconstruction model shares this problem on an unseen unit, so architecture tweaks alone may not fix it | ~~Fit μ/σ on id_06 normals~~ **Corrected:** a per-unit z-score is monotone, so it cannot change id_06's own AUC. Test with enrollment that changes the reference set instead (kNN bank, fine-tune); see `phase-1-attempt4-protocol.md` |
| F2 | **No level normalization** (`gain_db` 0, no per-clip gain) | Loudness differs between units and microphone positions. After standardization, a level offset shifts every pixel, and MSE grows quadratically with it. The error may largely track loudness | Correlate clip RMS with score within id_06. Re-score after subtracting each clip's mean log-Mel |
| F3 | **Per-bin standardization amplifies noise-floor bins** | MIMII is 6 dB SNR, with factory noise mixed in. Low-energy high-frequency bins get divided by small σ and weighted as heavily as the bins carrying the machine signal. The AE cannot predict noise, so those bins add large error that is unrelated to faults and varies by unit and recording | Break the error down by Mel band for normal vs abnormal clips. Try a global (not per-bin) σ, or score only the bands below about 4 kHz |
| F4 | **A fully convolutional AE generalizes too well** | With 3×3 kernels and a spatial bottleneck (8×8×4) it behaves like a local smoothing filter: it learns generic spectral texture, so it can also rebuild fault patterns (consistent with C5: pump id_02 dropped as capacity grew). There is no global bottleneck that forces it to learn this machine's specific spectrum | Add a dense bottleneck (flatten → 32–64 dims), or use the DCASE-2020 dense AE (5-frame × 128-Mel context). Compare on seen units first |
| F5 | **Averaging over the whole clip dilutes faults** | Faults that are intermittent or short (pump leaks, fan contamination) affect a few of the 19 patches. Averaging over all patches and all 2,048 pixels buries them | Re-score with max or top-k patch error, no retraining needed |
| F6 | **One shared model without unit conditioning** | Unit differences are mixed in with fault differences. DCASE 2021+ systems gain a lot from ID-classification (outlier-exposure) models, but those also need the target unit at training time | Later phase; it does not fix the zero-shot case under (c) |
| F7 | Small things: ConvT 4/2/1 checkerboard artifacts; the last patch is filled by repeating edge frames (9 frames repeated); 64 Mel bins (DCASE uses 128); a single 6 dB SNR | Each is likely worth < 0.02 AUC, but they add up | Try bilinear upsampling + conv, or drop the padded tail patch |

## 3. Suggested order (all cheap, mostly re-scoring existing checkpoints)

1. F5 and F3: re-score with top-k patches and band-limited error, using the saved Attempt 2 checkpoints; no training.
2. F2: per-clip mean subtraction, which needs retraining (about 5 minutes per type on GPU).
3. F1: the per-asset z-score using a held-aside set of id_06 normals. id_06 has already been inspected, so this is exploratory only; it shows whether calibration fixes the ranking.
4. F4: dense-bottleneck AE as a new pre-registered variant.

Item 3 only counts if it is written before any id_06 scores are looked at. A confirmatory
result needs a held-out unit nobody has inspected; the user approved that extra download
on 2026-12-17.
