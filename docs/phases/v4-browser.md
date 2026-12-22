# V4 offline browser benchmark

Run node tools/research/v4_browser.cjs from the workspace with the existing phase-2 export cache and Chrome. Requests are intercepted and fulfilled from local files. No server or app is launched. The script overwrites only experiments/v4/browser.json. Validation used node --check and verified 16 rows with finite mean absolute error and no provider exceptions.

The Windows 10.0.19045 VM reported AMD Ryzen 5 3600, 12 logical CPUs and 15.9 GiB RAM. Headless Chrome 158.0.8127.110 exposed WebGPU without an adapter name. Hardware acceleration and per-operator placement are unverified. ONNX Runtime Web 1.23.2 used a single WASM thread. Each inference processes the archived 19 standardized 32-frame patches from a development validation example. The two machine fixtures give ranges below. Warm medians use ten calls after three initial runs. First call timing excludes session initialization.

| Provider | Model | Precision | Graph bytes | First call ms | Warm median ms | Largest absolute error vs Python FP32 |
|---|---|---|---:|---:|---:|---:|
| WASM | V2 | FP32 | 262408 | 15.1-32.1 | 13.50-14.95 | .00000489 |
| WASM | V2 | FP16 | 132400 | 17.6-46.5 | 13.55-13.65 | .00414 |
| WASM | V3.1 | FP32 | 1042303 | 42.9-49.3 | 39.20-41.85 | .0000201 |
| WASM | V3.1 | FP16 | 523107 | 46.0-49.1 | 38.70-39.60 | .0832 |
| WebGPU | V2 | FP32 | 262408 | 12.3-956.4 | 7.55-7.90 | .00000763 |
| WebGPU | V2 | FP16 | 132400 | 5.7-746.3 | 5.50-7.00 | .0499 |
| WebGPU | V3.1 | FP32 | 1042303 | 9.6-313.1 | 7.90-13.55 | .0000168 |
| WebGPU | V3.1 | FP16 | 523107 | 7.0-283.3 | 5.95-6.45 | .1622 |

The runtime script took 112 ms locally. First WASM and WebGPU session setup took 870.5 and 137.8 ms respectively. Later sessions share runtime and shader caches, so comparisons depend on order. A separate JavaScript deviation transform on synthetic 15-second, 64-band input averaged 0.069 ms across 200 loops. Its single Float32 output buffer used 119552 bytes. This excludes audio decoding, STFT, allocation, transport and rendering.

Retain FP32 and a WASM fallback. Smaller FP16 files produced higher numerical drift. No new classification accuracy measurements, peak memory, network transfer, streaming or worker scheduling measurements were made. Graph size alone meets the 20 MB target. Phone performance, 15-second end-to-end latency and real-time factor remain unknown.
