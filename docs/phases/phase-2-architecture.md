# Exploratory spatial autoencoders

The Phase 1 zero-shot gate remains open. The controls in
`ml/src/pulsecheck_ml/models/spatial.py` share one forward pass. Construct
`SpatialAE(**run["arch"])`, load the matching weights, call `eval()` under
`torch.inference_mode()` and standardize with that run's training statistics.
Keep the feature configuration, split fingerprint and checkpoint together.
Batch normalization needs its saved running statistics. The original V2 loader
remains unchanged.

| V3.1 operation | Channels | Mel positions | Time positions |
| --- | ---: | ---: | ---: |
| Input | 1 | 128 | 32 |
| Stride 2 encoder 1 | 32 | 64 | 16 |
| Stride 2 encoder 2 | 64 | 32 | 8 |
| Stride 2 encoder 3 | 128 | 16 | 4 |
| Pointwise compression | 8 | 16 | 4 |
| Pointwise expansion | 128 | 16 | 4 |
| Transposed convolution 1 | 64 | 32 | 8 |
| Transposed convolution 2 | 32 | 64 | 16 |
| Linear output | 1 | 128 | 32 |

Encoder convolutions use 3 by 3 kernels and decoder convolutions use 4 by 4
kernels. Both use one cell of padding. Batch normalization precedes ReLU in
the three encoder stages and first two decoder stages. Each pointwise layer
uses ReLU. Both V2 and V3.1 reduce input element count eightfold. The latter
doubles the absolute number of latent values. Without pointwise projection,
128 channels yield 8,192 latent values. Widths 2, 4, 8 and 16 yield 128,
256, 512 and 1,024 respectively. Compression does not establish separability.

Set `norm` to `none`, `batch` or `group` (up to eight groups). Setting
`channels=(32,64,8), norm="none", bottleneck=None` restores the historical
V2 architecture. Changing only Mel count isolates resolution. Change only
the third channel width to examine capacity before adding normalization and
compression independently. A frequency kernel of 3, 5 or 7 gives nominal
encoder receptive fields of 15, 29 or 43 Mel positions by 15 frames.
Dilation two with kernel three spans 29 positions with gaps. These are
convolutional support bounds. Group normalization couples positions and
learned gradient support may differ.

The class returns signed patch residuals and squared heatmaps. Use
`pulsecheck_ml.localization` for overlap correction, padded-tail exclusion,
reference calibration and event extraction. Class scores weight patch
elements equally, including any supplied padding.

Run `uv run python -m pytest -q ml/tests/test_spatial.py`. All 17 cases
passed locally, including V2 weight interchange, deterministic inference,
BatchNorm state, finite gradients, dimensions, MAC counts and invalid inputs.
The pytest cache warning concerned a denied cache write.
