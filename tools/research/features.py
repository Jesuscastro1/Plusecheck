"""Source-only sensitivity diagnostic. Run from the repository root."""

import time

import numpy as np
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import log_mel, mel_filterbank
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.windows import patches
from screen import REG, ROOT, roles


def audit(machine):
    train, _, _ = roles(machine, "id_04")
    xs = [normalize(load_wav(ROOT / p)[0]) for p in train]
    probes = xs[::8]
    rng = np.random.default_rng(42)
    noisy = [x + rng.normal(size=x.shape).astype("float32") * x.std() / 10 for x in probes]
    for key in ("V2", "V2.1", "B3", "B4"):
        cfg = FeatureConfig(**{"n_mels": 128, **REG[key][1]})
        support = (mel_filterbank(cfg) > 0).sum(axis=1)
        start = time.perf_counter()
        clean = np.stack([log_mel(x, cfg) for x in xs])
        ms = 1000 * (time.perf_counter() - start) / len(xs)
        print(
            machine,
            key,
            support.min(),
            (support <= 2).sum(),
            clean.shape[-1],
            len(patches(clean[0])[1]),
            (cfg.n_fft + 31 * cfg.hop) / 16,
            round(ms, 2),
        )
        scale = clean.std(axis=(0, 2), keepdims=True)
        median = np.median(clean, axis=(0, 2), keepdims=True)
        mad = 1.4826 * np.median(abs(clean - median), axis=(0, 2), keepdims=True)
        for examples in ([x * 0.5 for x in probes], noisy):
            delta = np.stack([log_mel(x, cfg) for x in examples]) - clean[::8]
            # Subtract log power of the RMS ratio to simulate gain correction.
            ratio = np.array([x.std() / y.std() for x, y in zip(examples, probes, strict=True)])
            for d, s in [
                (delta, scale),
                (delta, clean.std()),
                (delta - delta.mean(axis=2, keepdims=True), scale),
                (delta - 2 * np.log(ratio[:, None, None]), scale),
                (delta, mad),
            ]:
                print(f"{np.sqrt(np.mean((d / np.maximum(s, 1e-6)) ** 2)):.5f}", end=" ")
            print()


if __name__ == "__main__":
    for machine in ("fan", "pump"):
        audit(machine)
