// Isolated offline probe, no app or HTTP server.
const fs = require("node:fs"),
  os = require("node:os"),
  path = require("node:path");
const { execFileSync } = require("node:child_process");
const {
  chromium,
} = require("../../.cache/exports/node_modules/playwright-core");
const root = ".cache/exports/",
  dist = root + "node_modules/onnxruntime-web/dist/",
  models = root + "models/";
const host = "https://offline.invalid/";
const reference = `
import json,numpy as np
from pulsecheck_dsp.personal import CFG
from pulsecheck_dsp.melspec import log_mel,mel_filterbank
x=np.random.default_rng(42).normal(0,.04,15*16000).astype(np.float32)
x[80000:96000]+=.09*np.sin(np.pi*np.arange(16000)/4)
m=log_mel(x,CFG)
assert CFG.n_fft==1024 and CFG.hop==512
print(json.dumps(dict(audio=x.tolist(),expected=m.ravel().tolist(),eps=CFG.epsilon,
filters=[[(int(i),float(b[i])) for i in np.flatnonzero(b)] for b in mel_filterbank(CFG)])))
`;
function probe({ audio, expected, eps, filters }) {
  const now = () => performance.now();
  const n = 1024,
    F = 1 + Math.floor((audio.length - n) / 512);
  const x = new Float32Array(audio),
    r = new Float64Array(n),
    j = new Float64Array(n);
  const windowFn = Float32Array.from(
    r,
    (_, i) => 0.5 - 0.5 * Math.cos((i * 2 * Math.PI) / n),
  );
  const bitrev = Uint16Array.from(r, (_, i) =>
    parseInt(i.toString(2).padStart(10, "0").split("").reverse().join(""), 2),
  );
  const sin = r.map((_, i) => Math.sin((-2 * Math.PI * i) / n)),
    cos = r.map((_, i) => Math.cos((-2 * Math.PI * i) / n));
  const mel = new Float32Array(filters.length * F),
    power = new Float32Array(n / 2 + 1);
  const canvas = document.createElement("canvas");
  canvas.width = F;
  canvas.height = filters.length;
  const ctx = canvas.getContext("2d"),
    img = ctx.createImageData(F, filters.length);
  const runs = [];
  for (let run = 0; run < 8; run++) {
    const start = now();
    for (let f = 0; f < F; f++) {
      j.fill(0);
      for (let i = 0; i < n; i++)
        r[bitrev[i]] = Math.fround(x[f * 512 + i] * windowFn[i]);
      for (let step = 2; step <= n; step *= 2) {
        for (let i = 0; i < n; i += step)
          for (let k = 0; k < step / 2; k++) {
            const a = i + k,
              b = a + step / 2,
              t = (k * n) / step;
            const re = cos[t] * r[b] - sin[t] * j[b],
              im = cos[t] * j[b] + sin[t] * r[b];
            r[b] = r[a] - re;
            j[b] = j[a] - im;
            r[a] += re;
            j[a] += im;
          }
      }
      for (let i = 0; i < power.length; i++)
        power[i] = r[i] * r[i] + j[i] * j[i];
      for (let b = 0; b < filters.length; b++) {
        let v = 0;
        for (const [i, w] of filters[b]) v += w * power[i];
        mel[b * F + f] = Math.log(v + eps);
      }
    }
    const stop = now();
    for (let i = 0; i < mel.length; i++) {
      img.data[4 * i + 1] = 200 + mel[i] * 24;
      img.data[4 * i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    runs.push({
      spectrogram_ms: stop - start,
      paint_submit_ms: now() - stop,
      total_ms: now() - start,
    });
  }
  return {
    frames: F,
    runs,
    max_abs_mel: mel.reduce(
      (a, v, i) => Math.max(a, Math.abs(v - expected[i])),
      0,
    ),
    simd: WebAssembly.validate(
      new Uint8Array([
        0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10,
        1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
      ]),
    ),
    worker_available: typeof Worker === "function",
    webgpu_available: !!navigator.gpu,
  };
}
async function modelsProbe() {
  const now = () => performance.now(),
    start = now();
  await new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.onload = resolve;
    script.onerror = reject;
    script.src = "ort.all.min.js";
    document.head.append(script);
  });
  const script_ms = now() - start;
  ort.env.wasm.numThreads = 1;
  const read = async (name) => (await fetch(name)).arrayBuffer();
  const rows = [];
  for (const family of ["fan", "pump"]) {
    const base = "V2-" + family + "-";
    const input = new Float32Array(await read(base + "fp32.input"));
    const reference = new Float32Array(await read(base + "fp32.output"));
    for (const precision of ["fp32", "fp16"]) {
      const bytes = await read(base + precision + ".onnx");
      const half = precision === "fp16";
      const tensor = new ort.Tensor(
        half ? "float16" : "float32",
        half ? new Uint16Array(new Float16Array(input).buffer) : input,
        [19, 1, 64, 32],
      );
      const samples = [],
        startup = [];
      let err = 0;
      for (let round = 0; round < 2; round++) {
        const start = now();
        const session = await ort.InferenceSession.create(bytes, {
          executionProviders: ["wasm"],
        });
        startup.push(now() - start);
        try {
          for (let i = 0; i < (round ? 1 : 8); i++) {
            const t = now(),
              y = (await session.run({ mel: tensor })).reconstruction.data;
            if (!round) samples.push(now() - t);
            const z = half
              ? new Float16Array(y.buffer, y.byteOffset, y.length)
              : y;
            if (z.length !== reference.length) throw Error("output size");
            for (let k = 0; k < z.length; k++)
              err = Math.max(err, Math.abs(z[k] - reference[k]));
          }
        } finally {
          await session.release();
        }
      }
      rows.push({
        family,
        precision,
        bytes: bytes.byteLength,
        startup_ms: startup,
        cold_ms: samples[0],
        warm_ms: samples.slice(1),
        max_abs_error: err,
      });
    }
  }
  return { rows, script_ms };
}
async function main() {
  const t = Date.now();
  const fixture = JSON.parse(
    execFileSync(".venv/Scripts/python.exe", ["-c", reference], {
      maxBuffer: 16000000,
    }),
  );
  const browser = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: ["--mute-audio"],
  });
  try {
    const page = await browser.newPage({ serviceWorkers: "block" });
    const assets = {};
    await page.route("**/*", (route) => {
      const url = route.request().url();
      if (url === host)
        return route.fulfill({
          contentType: "text/html",
          body: "<!doctype html>",
        });
      const name = url.slice(host.length);
      if (!url.startsWith(host) || !/^[a-zA-Z0-9.-]+$/.test(name))
        return route.abort();
      const file = (name.startsWith("ort") ? dist : models) + name;
      if (!fs.existsSync(file) || !fs.statSync(file).isFile())
        return route.abort();
      assets[name] = fs.statSync(file).size;
      return route.fulfill({
        path: file,
        contentType:
          {
            ".wasm": "application/wasm",
            ".mjs": "text/javascript",
            ".js": "text/javascript",
          }[path.extname(file)] || "application/octet-stream",
      });
    });
    await page.goto(host);
    const dsp = await page.evaluate(probe, fixture);
    const onnx = await page.evaluate(modelsProbe);
    if (
      !(dsp.max_abs_mel < 0.001) ||
      !onnx.rows.every((r) => Number.isFinite(r.max_abs_error))
    )
      throw Error("agreement check");
    const report = {
      experiment_id: "V41-E034",
      agent: 12,
      hypothesis: "Reusable FFT buffers support offline extraction",
      baseline: "V4.0 precomputed features",
      configuration: "Chrome headless single WASM thread",
      git_commit: "12878d1",
      dataset_version: "15s synthetic v1 + archived V2 patches",
      split: "development",
      enrollment: "none",
      seed: 42,
      training: "none",
      scoring: "pointwise absolute differences vs Python",
      threshold: "Mel max error below 0.001",
      runtime_s: (Date.now() - t) / 1000,
      memory_mb: null,
      metrics: { dsp, onnx, assets },
      chrome: browser.version(),
      cpu: os.cpus()[0].model,
      failures: "No device, actual detection or enhancement benchmark.",
      recommendation: "Validate on consumer hardware.",
      reproduction: "node tools/research/v41_browser.cjs",
      artifacts: ["experiments/v41/browser.json", "docs/v41/browser.md"],
    };
    fs.writeFileSync(
      report.artifacts[0],
      JSON.stringify(report, null, 2) + "\n",
    );
    console.log(
      dsp.runs.map((r) => r.total_ms),
      dsp.max_abs_mel,
      onnx.rows.map((r) => [
        r.family,
        r.precision,
        r.max_abs_error,
        r.cold_ms,
        r.warm_ms.sort((a, b) => a - b)[3],
      ]),
      assets,
    );
  } finally {
    await browser.close();
  }
}
main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
