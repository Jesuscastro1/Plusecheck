"""Agent 07: DSP feature families aimed at fan 00, applied identically to all six units.

hires  : Welch log power, 4096-point segments (3.9 Hz bins), 0-8 kHz
tonal  : hires minus a 31-bin running median (narrowband peaks)
mel    : 128-band log mel energies
mod    : amplitude-modulation spectrum (0-62 Hz) of 16 log-spaced band envelopes

Scoring per draw uses the five healthy references only: robust per-bin deviation
|q - median| / max(1 dB, 1.4826 * MAD), pooled by mean and by top-10% bins, then the
Agent 02 max-reference normalization (query minus the largest leave-one-out reference
score). No labels, no per-unit feature switching.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import stft, welch

from experiments.v4.development import load

from .common import ROOT, banks, dataset

SR = 16000
FEATS = ("hires", "tonal", "mel", "mod")


def mel_bank(n_fft=1024, n_mels=128):
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    edges = hz(np.linspace(mel(20), mel(SR / 2), n_mels + 2))
    f = np.linspace(0, SR / 2, n_fft // 2 + 1)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(0, np.minimum((f - lo) / (mid - lo), (hi - f) / (hi - mid)))


MEL = mel_bank()
BANDS = np.geomspace(50, 8000, 17)


def extract(path):
    x = load(path)[: SR * 10].astype(np.float64)
    _, p = welch(x, SR, nperseg=4096)
    hires = 10 * np.log10(np.maximum(p, 1e-20))
    tonal = hires - median_filter(hires, 31, mode="nearest")
    _, _, z = stft(x, SR, nperseg=1024, noverlap=896)  # 125 frames/s
    power = np.abs(z) ** 2
    mel = 10 * np.log10(np.maximum(MEL @ power.mean(axis=1), 1e-20))
    f = np.linspace(0, SR / 2, power.shape[0])
    mod = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:], strict=True):
        env = power[(f >= lo) & (f < hi)].sum(axis=0)
        env = env / max(env.mean(), 1e-20) - 1
        spec = np.abs(np.fft.rfft(env * np.hanning(env.size)))[1:65] ** 2
        mod.append(10 * np.log10(np.maximum(spec, 1e-20)))
    out = dict(hires=hires, tonal=tonal, mel=mel, mod=np.concatenate(mod))
    return {k: v.astype(np.float32) for k, v in out.items()}


def features(data):
    path = ROOT / "dsp_features.npz"
    want = [p for b in data for p in b["paths"].tolist()]
    if path.exists():
        with np.load(path) as z:
            if z["paths"].tolist() == want:
                return {k: z[k] for k in FEATS}
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(extract, want, chunksize=16))
    out = {k: np.stack([r[k] for r in rows]) for k in FEATS}
    np.savez(path, paths=np.array(want), **out)
    return out


def score(x, rows, ref):
    r = x[ref]
    med = np.median(r, axis=0)
    scale = np.maximum(1.0, 1.4826 * np.median(abs(r - med), axis=0))
    d = abs(x[rows] - med) / scale
    k = max(1, d.shape[1] // 10)
    return dict(mean=d.mean(axis=1), top=np.sort(d, axis=1)[:, -k:].mean(axis=1))


def build(data, feats, n):
    out = {}
    start = 0
    for b in data:
        m = len(b["paths"])
        unit = {k: v[start : start + m].astype(np.float64) for k, v in feats.items()}
        start += m
        for idx in banks(b, n):
            for name, x in unit.items():
                q = score(x, slice(0, 208), idx)
                self_ = [score(x, idx[k : k + 1], np.delete(idx, k)) for k in range(5)]
                for pool_, v in q.items():
                    out.setdefault(f"F_{name}_{pool_}_raw", []).append(v)
                    top = max(s[pool_][0] for s in self_)
                    out.setdefault(f"F_{name}_{pool_}_max", []).append(v - top)
    return {k: np.array(v).reshape(6, n, 208) for k, v in out.items()}


def main():
    data, _ = dataset()
    t0 = time.perf_counter()
    feats = features(data)
    times = {"extract": time.perf_counter() - t0}
    for n in (5, 30, 100):
        t = time.perf_counter()
        np.savez(ROOT / f"dsp{n}.npz", **build(data, feats, n))
        times[n] = time.perf_counter() - t
    meta = dict(
        agent=7,
        track="healthy-only",
        features={k: list(v.shape) for k, v in feats.items()},
        scoring="robust per-bin deviation (1 dB floor), mean/top10 pooling, raw and "
        "max-reference normalized",
        runtime_s=times,
        reproduction="uv run python -m experiments.v42.dsp",
    )
    Path(__file__).with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(times)


if __name__ == "__main__":
    main()
