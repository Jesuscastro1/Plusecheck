# Full-source export and playback checks

**Before every web launch, remind the user that the target host is a loud VM.**
Use the client near the asset for recording. Noise can invalidate comparisons.
Client capability, capture permissions and HTTPS need separate validation.

All four V2 and V3.1 full-source checkpoints from the exploratory id_04 fold
(seed 42) exported to fixed-shape ONNX opset 17 in FP32 and FP16. Each graph
accepts 19 standardized single-channel patches, 64 or 128 Mel bins and
32 frames per patch. Keep the matching training statistics and feature
configuration with each checkpoint. The graph only reconstructs patches.

## Measurements

| Model and type | CPU FP32 ms | CPU FP16 ms | WASM ms | WebGPU ms | FP32 AUC | FP16 AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 fan | 6.04 | 6.64 | 18.10 | 4.90 | .63222 | .63222 |
| V2 pump | 5.50 | 5.12 | 16.35 | 5.40 | .39296 | .39278 |
| V3.1 fan | 14.02 | 16.58 | 58.75 | 8.05 | .53713 | .53713 |
| V3.1 pump | 16.18 | 18.41 | 59.35 | 7.40 | .42981 | .42907 |

These are median session inference times on this VM after three warmups.
They exclude loading, audio processing, localization and enhancement.
Other concurrent work can affect timings. They provide no phone or laptop
latency guarantee.

- CPU used one ONNX Runtime compute thread, 208 distinct inspected id_04
  recordings per model and machine type, and the original patch mean MSE.
  All eight graphs passed ONNX checker. FP32 matched PyTorch AUC exactly
  and the largest absolute reconstruction difference was 0.00004775.
  FP16 reduced graph sizes from 262,408 to 132,400 bytes for V2 and
  1,042,303 to 523,107 bytes for V3.1. FP16 graph AUC fell by at most
  0.000741. Peak absolute drift reached 0.104, so event thresholds need
  a separate check. CPU execution can promote operators internally.
- Headless Chrome 158 used ONNX Runtime Web FP32 with one WASM thread
  or a requested WebGPU provider. Chrome reported a nonfallback adapter.
  Operator placement was not profiled. Ten measured runs reused the first
  source validation recording per checkpoint. The first output differed
  from PyTorch by at most 0.0000201 across all browser runs. Browser AUC
  remains unmeasured.
- A muted playback check switched between the first dashboard original
  and both medium-strength enhancements. Each file decoded to ten seconds
  and its playhead advanced by over 150 ms. Perceptual quality is untested.

Exact metrics and browser version are in `experiments/phase-2/export.csv`
and `experiments/phase-2/export-web.json`. Prefer FP32 as the numerical
reference. Neither precision resolves the pump inversion.

## Reproduction

Start at the workspace root with the full-source runs and listening examples
present, the ML environment active and installed Chrome. Optional packages
stay local to the ignored cache. Initial package downloads failed under the
network sandbox and succeeded on a scoped retry.

```powershell
uv pip install --cache-dir .cache/uv --target .cache/exports/deps --only-binary :all: --no-deps onnx==1.19.1 onnxruntime==1.23.2 ml-dtypes==0.5.3 flatbuffers==25.9.23
npm.cmd install --cache .cache/npm --prefix .cache/exports --no-audit --no-fund --ignore-scripts onnxruntime-web@1.23.2 playwright-core@1.56.1
$env:PYTHONPATH=".cache/exports/deps"
.venv\Scripts\python.exe tools/research/export_cpu.py
```

PyTorch warned about the legacy TorchScript exporter and tracing shape
checks as constants. Fixed input dimensions are intentional. The ignored
`.cache/exports/models` folder holds models and private validation tensors.

**The target host is a loud VM.** Record on the client near the asset.
Noise may invalidate comparisons. Host capability and HTTPS still need
validation. This test launches a temporary loopback server, plays existing
files muted and closes the browser. Run only after the reminder.

```powershell
node tools/research/export_web.cjs
```
