"""Development-only resolution, robust scaling and aggregation screen."""

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.localization import events
from pulsecheck_dsp.melspec import mel_filterbank
from scipy.signal import hilbert, welch
from scipy.stats import kurtosis, trim_mean
from threadpoolctl import threadpool_limits

from .localization import SEEDS, SR, challenge, pools
from .localization.__main__ import auc

FFTS = (256, 512, 1024, 2048)


def decibels(p):
    return 10 * np.log10(np.maximum(p, 1.0e-10))


def descriptors(x):
    """Feature matrices are frequencies by frame. Cache spectra shared across features."""
    features = {}
    for n in FFTS:
        frames = np.lib.stride_tricks.sliding_window_view(x, n)[:: n // 2]
        spectrum = abs(np.fft.rfft(frames * np.hanning(n + 1)[:-1])).T
        power = spectrum**2
        features[f"linear_{n}"] = decibels(power)
        if n >= 512:
            for b in [64, 128] if n >= 1024 else [64]:
                cfg = FeatureConfig(n_fft=n, hop=n // 2, n_mels=b)
                features[f"mel_{n}_{b}"] = decibels(mel_filterbank(cfg) @ power)
        if n == 1024:
            features["crest"] = decibels((abs(frames).max(1) ** 2 / np.mean(frames**2, 1))[None, :])
            features["flatness"] = decibels(
                np.exp(np.log(power + 1.0e-12).mean(0)) / power.mean(0)
            )[None, :]
            features["flux"] = decibels(np.maximum(np.diff(spectrum, axis=1), 0.0) ** 2).mean(0)[
                None, :
            ]
            features["kurtosis"] = kurtosis(power, axis=1, fisher=False)[:, None]
            freq, psd = welch(x, SR, nperseg=1024, noverlap=512)
            features["welch"] = decibels(psd)[:, None]
            features["harmonic"] = decibels(sum(power[j * np.arange(1, 171)] for j in (1, 2, 3)))
    env = abs(hilbert(x))
    modulation = abs(np.fft.rfft((env - env.mean()) * np.hanning(len(env)))) ** 2
    features["envelope"] = decibels(modulation[1:501, None])
    features["periodicity"] = decibels(
        np.max(modulation[5:101]) / np.mean(modulation[5:101])
    ).reshape(1, 1)
    return features


def reference(clips):
    output = {}
    for key in clips[0]:
        values = np.concatenate([c[key] for c in clips], axis=1)
        median = np.median(values, axis=1, keepdims=True)
        scale = np.maximum(2.0, 1.4826 * np.median(abs(values - median), axis=1, keepdims=True))
        output[key] = (median, scale)
    return output


def robust(refs):
    key = "mel_1024_64"
    frames = np.concatenate([r[key] for r in refs], axis=1)
    q05, q25, q50, q75, q95 = np.percentile(frames, [5, 25, 50, 75, 95], axis=1, keepdims=True)
    smooth = trim_mean(frames, 0.1, axis=1)[:, None]
    # Ridge-stabilized covariance from reference frames only. Frames are correlated.
    cov = np.cov(frames)
    precision = np.linalg.inv(0.5 * cov + 0.5 * np.diag(np.diag(cov)) + 4 * np.eye(len(cov)))

    def evaluate(x):
        d = x - q50
        return dict(
            iqr=tail(abs(d) / np.maximum((q75 - q25) / 1.349, 2)),
            trimmed=tail(abs(x - smooth) / np.maximum((q75 - q25) / 1.349, 2)),
            percentile=tail(np.maximum(x - q95, q05 - x)),
            shrinkage=tail(np.sqrt(np.maximum(0, ((precision @ d) * d).sum(0)))),
        )

    return evaluate


def tail(a):
    n = max(1, int(np.ceil(a.size * 0.05)))
    return float(np.partition(a.ravel(), -n)[-n:].mean())


def run():
    start = time.perf_counter()
    records = []
    digest = hashlib.sha256()
    for index, (refs, x, meta) in enumerate(challenge("development")):
        if not index:
            clips = [descriptors(r) for r in refs]
            ref = reference(clips)
            alternatives = robust(clips)
            digest.update(refs.tobytes())
        digest.update(x.tobytes())
        desc = descriptors(x)
        scores = {}
        for key, (center, scale) in ref.items():
            delta = desc[key] - center
            z = abs(delta) / scale
            scores[key] = tail(z)
            if key == "mel_1024_64":
                scores.update(alternatives(desc[key]))
                scores.update(pools(z, delta, events(z, delta)))
        records.append(dict(meta, scores=scores))
    result = {}
    for name in records[0]["scores"]:
        controls = [r["scores"][name] for r in records if not r["truth"]]
        result[name] = {
            duration: auc(
                [r["scores"][name] for r in records if r["truth"] and r["duration"] == duration],
                controls,
            )
            for duration in ["short", "long"]
        }
    payload = dict(
        experiment_id="v43-pooling-development",
        seed=SEEDS["development"],
        dataset_sha256=digest.hexdigest(),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seconds=time.perf_counter() - start,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        resolution={n: dict(bin_hz=SR / n, window_s=n / SR, hop_s=n / (2 * SR)) for n in FFTS},
        command="python -m experiments.v43.pooling",
        auc=result,
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
