# E034 • Offline Chrome timing

Run node tools/research/v41_browser.cjs with local phase 2 exports, Chrome and the project Python environment. No app or server runs. All requests use intercepted fixture files. See experiments/v41/browser.json for hardware, asset bytes, per-call timings and first and repeat session startup.

The DSP test converts 15 seconds of seeded 16 kHz noise with a tone burst into 64 log-Mel bands using reusable typed arrays, sparse filter weights and a periodic Hann FFT. It submits a canvas image. The first pass took 46.9 ms and seven later passes had a median of 27.5 ms. Maximum absolute difference from Python was 4.77e-7. Timing excludes fixture generation, transfer, allocation, display composition and audio decoding.

The separate V2 test runs 19 cached patches per call under one WASM thread. Fan and pump FP32 first calls took 32.4 and 19.0 ms, warm medians 16.8 and 18.9 ms. Maximum error against the archived Python reference stayed below 0.000005. FP16 reduced model size from 262408 to 132400 bytes but maximum error rose to 0.00414 or less. FP16 is reduced precision, not INT8. Runtime WASM alone consumed 23824254 uncompressed bytes. Lazy loading and a DSP-first path warrant testing.

This VM probe does not measure full analysis, peak memory, enhancement, consumer hardware, network downloads, detection changes, worker offloading, WebGPU execution, embeddings or hybrid inference. No three-second end-to-end target is claimed.
