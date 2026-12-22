# Dense architecture and CPU deployment study

## Evidence reviewed before implementation

The [DCASE 2020 baseline](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds)
concatenates five 128-band log Mel frames (64 ms windows, 32 ms step),
with four 128-unit hidden layers on each side of an eight-unit bottleneck,
BatchNorm and ReLU, then linear reconstruction of 640 values. It trains
on normals with Adam at 0.001 for 100 epochs, batch size 512. Averaged
squared error ranks recordings. Development AUC/pAUC in percent were
65.83/52.45 for fans and 72.89/59.99 for pumps as reproduced in
[Ribeiro et al., Table 2](https://arxiv.org/pdf/2006.10417).

Ribeiro's dense model uses five 128-band frames, four 512-unit hidden
layers per side and eight latent values. MSE training used Adam at
0.001, batch 512, at most 100 epochs with ten-epoch validation patience.
Reconstruction error produced development AUC/pAUC of 72.03/53.25 for
fans and 73.06/60.94 for pumps. See the [research review](phase-2-research.md)
for the associated code and other machines. Both published experiments use
DCASE development data with healthy examples of the evaluated IDs. Their
scores cannot establish zero-shot performance on held-out PulseCheck units
or event localization quality. DN1 halves input bands relative to DCASE.

## Architecture and counts

[dense21.py](../../tools/research/dense21.py) returns a model, context
length and hop from dense(key). Input and linear output are shaped
[windows, 1, Mel bins, frames]. The corrected 128-band features for DN2
and V3.1 use a 100 Hz lower cutoff, 1,024 FFT samples and 512 hop samples
as configured by [data21.py](../../tools/research/data21.py). Other dense
models use the 64-band, 20 Hz control. All use 16 kHz audio.

DN1 flattens 64 by 5 values, uses four 128-wide layers, an eight-value
latent layer and four more 128-wide layers before the final projection.
Every hidden layer including the bottleneck has BatchNorm and ReLU.
DN1 doubles as the reference for DN3 context 5, DN4 width 8 and DN6
BatchNorm. DN6 replaces BatchNorm with LayerNorm or omits normalization.
DN5 preserves the original V2 convolutional stages and inserts two
linear layers with ReLU to compress and expand its 8 by 8 by 4 activation.
All three DN5 variants keep the same V2 encoder geometry. Compression
and added projection parameters both change. Spatial V3.1 is unchanged.

**DN1 has 185,688 parameters.** Two 320 by 128 projections, six 128 by 128
matrices and two 128 by 8 projections contribute 182,272 weights. Biases
add 1,352 and affine normalization adds 2,064. The proposed 260,000 to
280,000 range matches DN2 with 640 inputs. DN1 has 2.86 times the V2
parameter count. Treat DN5-8 versus V2 as the closer size comparison.
Equal channel counts in spatial and dense models do not imply equal
latent size. V2 carries 256 values versus eight in DN5-8.

## Measured CPU export probe, example weights

Each model received one deterministic synthetic feature clip of 311 frames
corresponding to ten seconds. A five-frame context spans 192 ms from
the beginning of the first analysis window through the end of the last.
Window starts advance 32 ms except for DN5 and spatial models, which use
16-frame hops with a final end-aligned patch. All windows are processed
in one batch. Timings are medians of 20 runs after three warmups on the
shared VM with one CPU compute thread. ORT denotes ONNX Runtime.
The [CSV](../../experiments/phase-2.1/dense-example.csv) includes p95,
graph bytes, versions, per-window MACs and absolute error. Parameter
storage counts FP32 trainable values and excludes buffers. MACs count
linear and convolution weights at logical sites, including padded taps
and transposed-convolution input sites. Activation, bias and normalization
operations are excluded.

| Model | Windows | Latent | Parameters | FP32 bytes | MACs per clip | Torch ms | ORT ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DN1 | 307 | 8 | 185688 | 742752 | 55957504 | 1.75 | 6.34 |
| DN2 | 307 | 8 | 267928 | 1071712 | 81106944 | 2.33 | 6.93 |
| DN3-11 | 301 | 8 | 284376 | 1137504 | 84453376 | 2.40 | 6.85 |
| DN3-32 | 280 | 8 | 629784 | 2519136 | 174899200 | 4.82 | 8.19 |
| DN4-4 | 307 | 4 | 184652 | 738608 | 55643136 | 1.74 | 6.39 |
| DN4-16 | 307 | 16 | 187760 | 751040 | 56586240 | 1.76 | 6.99 |
| DN4-32 | 307 | 32 | 191904 | 767616 | 57843712 | 1.81 | 6.62 |
| DN5-8 | 19 | 8 | 69361 | 277444 | 140161024 | 9.07 | 4.01 |
| DN5-16 | 19 | 16 | 73465 | 293860 | 140238848 | 8.23 | 4.06 |
| DN5-32 | 19 | 32 | 81673 | 326692 | 140394496 | 8.20 | 4.00 |
| DN6-layer | 307 | 8 | 185688 | 742752 | 55957504 | 1.86 | 1.69 |
| DN6-none | 307 | 8 | 183624 | 734496 | 55957504 | 1.49 | 1.14 |
| V2 | 19 | 256 | 65001 | 260004 | 140083200 | 8.28 | 4.00 |
| V3.1 | 19 | 512 | 259625 | 1038500 | 516128768 | 22.70 | 12.42 |

All 14 fixed-shape FP32 graphs passed opset 17 checker validation and
output parity at relative tolerance 1e-4 and absolute tolerance 1e-5.
Maximum absolute discrepancy was 1.79e-6. PyTorch warned about legacy
TorchScript export and tracing spatial shape checks as constants. Input
geometry is intentionally fixed. Exported graphs in the ignored cache
contain example seed 42 weights. Use trained graph checks before release.

DN1 took less Torch time and more ORT time than V2 despite fewer MACs.
A hop of two would reduce its window count from 307 to 154, but these
VM timings alone do not justify changing hop without short-event recall
tests. Compute excludes loading, DSP, window assembly, map merging and
enhancement. These measurements do not predict mobile speed or detection
quality. No phone, browser or trained-model test is claimed here.

## Reproduction

Optional ONNX packages are required only for deployment checks. The
workspace environment did not directly include onnxruntime. Use the
existing local dependency cache described in the [export notes](phase-2-export.md).
From repository root in PowerShell run the following.

~~~powershell
$env:PYTHONPATH=".cache/exports/deps"
$env:OMP_NUM_THREADS=1
$env:OPENBLAS_NUM_THREADS=1
.venv/Scripts/python.exe tools/research/dense21.py
.venv/Scripts/python.exe -m pytest -q -o cache_dir=.pytest_cache ml/tests/test_dense21.py
~~~

The focused suite passed 14 tests including live DN1 and DN5-8 exports.
Without optional dependencies the live export test skips. Shape, gradient,
normalization, count and fixture checks require only the ML environment.
Run the following after the named fan id_00 seed 42 checkpoints exist
in ml/artifacts/corrections/runs. Missing weights raise an error. A
separate CSV records checkpoint hashes and avoids overwriting the example
benchmark. The input fixture remains synthetic for this deployment probe.

~~~powershell
.venv/Scripts/python.exe tools/research/dense21.py --trained DN1 DN5-8 V2 V3.1
~~~

## Trained check

All 14 trained fan 00 seed 42 graphs passed ONNX validation and CPU Runtime output parity on the fixed clip fixture. Maximum absolute error was 3.46e-6. See [trained timing, checkpoint hashes and cost](../../experiments/phase-2.1/dense-trained.csv). DN1 uses 307 windows per 10-second clip with median model time 1.77 ms in PyTorch and 6.28 ms in ONNX Runtime on this host. No hop increase was needed here. The exporter warns about legacy tracing and a constant shape guard, so the parity claim applies only to these fixed inputs. Phone throughput remains unmeasured.
