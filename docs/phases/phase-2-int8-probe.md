# Isolated INT8 transpose check

Run `uv run python tools/research/int8_probe.py` on CPU. The local run used
PyTorch 2.11.0+cu128, one compute thread and the oneDNN quantized engine.
No trained weights or audio enter this probe.

A scalar integer oracle scatters three sparse impulses across a padded
4 by 4 transpose kernel with repeating integer weights -2 through 2.
Input and weight scales are 0.5 and 0.25. Bias and outputs use steps of
0.125 with output zero point 117. All values are exactly representable
without saturation. The FP32 transpose matches the scalar oracle exactly.

| Input to output channels | Wrong elements at stride 1 | Wrong elements at stride 2 |
| --- | ---: | ---: |
| 2 to 3 | 62 | 68 |
| 8 to 64 | 1495 | 1750 |
| 128 to 64 | 1506 | 1734 |
| 64 to 32 | 733 | 859 |
| 32 to 1 | 0 | 0 |

These are per-case native quantized transpose counts on two 3 by 4 input
grids. Input zero points 4 and 128 produced the same counts. Changing
input or weight storage from contiguous to channels-last also gave the
same counts. Peak absolute error for each failing contiguous-weight
case was 1.5, equivalent to twelve output steps. This localizes a
correctness problem to the native multi-output transpose path in this
environment. Its underlying library cause remains unverified.

For all 20 stride-two cases, replacing the transpose with a 3 by 3
convolution predicting four interleaved spatial phases followed by
PixelShuffle matched the scalar oracle exactly in both FP32 and INT8.
The script asserts these equalities and reports native errors so a
future backend fix can be detected. Use the polyphase runs for
quantization sensitivity. Native path AUC includes implementation error.
The toy probe does not measure whole-model calibration, latency or
deployment-device behavior.
