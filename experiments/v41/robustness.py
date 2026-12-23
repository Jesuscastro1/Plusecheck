"""Paired microphone and simulated environment challenge, MIMII development only."""

import json
import time
from pathlib import Path

import numpy as np
from pulsecheck_dsp.conditions import describe
from scipy.signal import fftconvolve, resample_poly

from experiments.v4.development import load

from .cache import UNITS, vector
from .study import cutoff, load_features

GAINS = range(-12, 13, 3)


def transforms(x, rng):
    n = len(x)
    noise = rng.normal(size=n) * np.std(x) * 0.1
    pulse = np.zeros(1601)
    pulse[[0, 650, 1600]] = [1.0, 0.3, 0.15]
    return dict(
        noise20=x + noise,
        echo=fftconvolve(x, pulse)[:n],
        coloration=x - 0.5 * np.r_[x[0], x[:-1]],
        resample=resample_poly(resample_poly(x, 3, 4), 4, 3)[:n],
        compression=np.tanh(3 * x) / 3,
        agc=x * 10 ** (0.3 * np.sin(2 * np.pi * np.arange(n) / 32000)),
        faster=resample_poly(x, 100, 103),
    )


def measure(data):
    rng = np.random.default_rng(41)
    records = {}
    state = []
    for i, b in enumerate(data):
        y = b["labels"]
        e = b["10_envelope"].astype(float)
        paths = b["paths"]
        idx = b["banks"][0, :5]
        ref = np.median(e[idx], axis=0)
        cases = {}
        subset = np.r_[np.where(y == 0)[0][:12], np.where(y == 1)[0][:12]]
        for j in subset:
            x = load(paths[j])
            for name, v in {"matched": x, **transforms(x, rng)}.items():
                score = vector(v.astype("float32"))["envelope"]
                cases.setdefault(name, []).append((score, np.max(abs(v)) >= 0.999))
            timeline = describe(x)["timeline"]
            state.append((int(y[j]), len(timeline)))
        for name, rows in cases.items():
            value = np.stack([r[0] for r in rows]).astype(float) - ref
            clipped = sum(int(r[1]) for r in rows)
            records.setdefault(name, []).append((value, y[subset], clipped))
        # Welch power scales quadratically with gain. Use the exact unfloored dB shift.
        peaks = np.array([np.max(abs(load(q))) for q in paths[:208]])
        for g in GAINS:
            delta = e[:208] - ref + g
            records.setdefault(f"gain{g}", []).append(
                (delta, y, int(sum(peaks * 10 ** (g / 20) >= 0.999)))
            )
        print(UNITS[i], flush=True)
    results = {}
    for k, rows in records.items():
        scores = {}
        for name, weight in [("raw", 0), ("compensated", 1), ("combined", 0.5)]:
            errors = []
            for i, (delta, y, _) in enumerate(rows):
                train = []
                for j, (d, labels, _) in enumerate(records["gain0"]):
                    if i != j:
                        raw = d[labels == 0]
                        train.extend(
                            abs(raw - weight * np.median(raw, axis=1)[:, None]).mean(axis=1)
                        )
                threshold = cutoff(np.asarray(train), 0.05)
                pred = (
                    abs(delta - weight * np.median(delta, axis=1)[:, None]).mean(axis=1)
                    >= threshold
                )
                errors.append([pred[y == 0].mean(), 1 - pred[y == 1].mean()])
            fpr, fnr = np.mean(errors, axis=0)
            scores[name] = dict(fpr=float(fpr), fnr=float(fnr))
        results[k] = dict(
            metrics=scores, would_clip=sum(r[2] for r in rows), count=sum(len(r[1]) for r in rows)
        )
    return results, dict(recordings=len(state), multiple_segments=sum(n > 1 for _, n in state))


def main():
    start = time.perf_counter()
    results, state = measure(load_features())
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(
            dict(
                results=results,
                timeline=state,
                runtime_s=time.perf_counter() - start,
                seed=41,
                command="uv run python -m experiments.v41.robustness",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
