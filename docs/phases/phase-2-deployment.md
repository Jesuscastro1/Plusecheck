# Exploratory CPU deployment measurements

The Windows VM ran PyTorch 2.11.0+cu128 on CPU with one compute thread per
process. Run these separately after the seed 42 fan id_04 screening runs.

```powershell
uv run python tools/research/benchmark.py V2
uv run python tools/research/benchmark.py V3.1
```

Each run used the first 10-second training clip and five other training
clips as a healthy reference for timing only. The timed pipeline starts from
decoded mono samples and includes normalization, Mel features, standardization,
patching, batched reconstruction, residual merging, calibration, event
detection and waveform enhancement. Loading, calibration fitting and playback
are excluded. Values are median / 95th percentile milliseconds over 20
repetitions after five warmups. Patch timing is separate.

| Stage | V2 | V3.1 |
| --- | ---: | ---: |
| Prepare | 7.84 / 12.21 | 7.51 / 8.28 |
| Forward, one patch | 1.53 / 2.08 | 2.59 / 3.29 |
| Forward, all patches | 10.29 / 14.05 | 23.54 / 27.30 |
| Localization | 1.09 / 1.61 | 1.28 / 1.56 |
| Enhancement | 20.60 / 23.63 | 19.02 / 21.22 |
| Complete pipeline | 39.65 / 49.87 | 51.44 / 56.10 |

| Cost | V2 | V3.1 |
| --- | ---: | ---: |
| Trainable parameters | 65,001 | 259,625 |
| FP32 weight bytes | 260,004 | 1,038,500 |
| Convolution MACs per patch | 7,372,800 | 27,164,672 |
| Peak process working set before export, MiB | 516.46 | 528.60 |

Peak working set includes the interpreter, libraries and initialization.
The memory counter assumes 64-bit Windows. Dense convolution MACs include
padding, count transpose kernels per input position and omit normalization,
bias and activation operations. Both meet the 5 MB weight goal. V2 has the
lower compute cost. Other host activity may affect these timings.

Both fixed-shape `torch.export` modules reproduced their eager outputs with
maximum absolute error zero on this input. The optional Triton flop counter
was unavailable. No phone, laptop, browser runtime, ONNX, FP16 or INT8
performance follows from this test. Validate exported models on representative
hardware and compare paired AUC and localization before selecting precision.

## Weight rounding sensitivity

Run `uv run python tools/research/quantize.py`. Each run compares the
saved seed 42 FP32 screening scores against scores from the same checkpoint
on the same 208 id_04 recordings. Round each convolutional output channel
to a symmetric signed grid from -127 to 127, using its maximum absolute
weight for the scale, then restore FP32 values. Biases, normalization and
activations remain in FP32. Arithmetic runs on one CPU thread.

| Screen | FP32 AUC | Rounded AUC | Drop |
| --- | ---: | ---: | ---: |
| V2 fan | 0.902037 | 0.902037 | 0.000000 |
| V2 pump | 0.258889 | 0.258981 | -0.000093 |
| V3.1 fan | 0.865926 | 0.865741 | 0.000185 |
| V3.1 pump | 0.213426 | 0.213333 | 0.000093 |

The maximum observed drop was below 0.0002. Pump performance remained
inverted. The 0.02 deployment tolerance still requires an actual quantized
runtime test, including activation precision, on independent data.

## Actual CPU quantization follow-up

Run from the project root with the same environment and original screening
checkpoints. This host exposes the oneDNN quantized backend in PyTorch.
See the [scalar probe](phase-2-int8-probe.md) before interpreting timing.

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
python tools/research/int8_probe.py
python tools/research/int8.py --mode native
python tools/research/int8.py --mode polyphase
~~~

Fold evaluation-mode BatchNorm into each preceding convolution. Verify FP32
parity on the first calibration input. Use all 64 training normals to find
activation minima and maxima, including zero. Quantize activations as
unsigned affine bytes and weights as symmetric signed bytes per tensor.
The model consumes and returns float tensors. Record model-only forward
time including activation conversion, using a single thread during other
work. Each observation uses all patches of one recording. Compare against
the folded original FP32 network. Reject the native transpose implementation
on this build. V3.1 fan AUC fell by .346, and a synthetic scalar calculation
showed native multi-output errors even with exactly representable inputs.
Higher pump AUC in this path cannot be interpreted as a real improvement.

The alternative 3 by 3 convolution produces four spatial phases per output
channel. PixelShuffle interleaves them. This preserves boundary behavior
for the exact kernel geometry tested. Seven tests cover output and gradient
equivalence, tiny inputs, bias and invalid geometry. It spends extra
storage and operations on zeros. No model is retrained.

| Screen | Folded AUC | INT8 AUC | Drop | Median FP32 / INT8 ms | Serialized INT8 state bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 fan | .90204 | .90185 | .00019 | 8.44 / 10.40 | 126933 |
| V2 pump | .25889 | .25287 | .00602 | 8.34 / 10.15 | 126933 |
| V3.1 fan | .86593 | .87944 | -.01352 | 23.38 / 28.50 | 478013 |
| V3.1 pump | .21343 | .20972 | .00370 | 22.19 / 27.70 | 478013 |

[Native observations](../../experiments/phase-2/int8-native.csv) and
[polyphase observations](../../experiments/phase-2/int8-polyphase.csv)
include output error and partial AUC. The polyphase screen met the .02
absolute AUC tolerance on these units. Output differences remain, and
the slower timing does not justify selecting this backend for deployment.
Serialized state excludes the runtime. Neither CPU observations nor the
controlled probe establish device compatibility or localization parity.
