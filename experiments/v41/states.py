"""Inspect acoustic regimes using only each enrollment for clustering."""

import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from experiments.v4.development import load
from experiments.v41.study import UNITS, assess, load_features


def windows(x):
    if len(x) != 160000:
        raise ValueError("Expected 10 seconds")
    frames = x.reshape(10, 16000)
    rms = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    power = abs(np.fft.rfft(frames * np.hanning(16000))) ** 2
    p = power / (power.sum(axis=1, keepdims=True) + 1e-16)
    flux = abs(np.diff(p, axis=0, prepend=p[:1])).sum(axis=1)
    return np.column_stack(
        [
            rms,
            np.diff(rms, prepend=rms[0]),
            flux,
            (p * np.arange(p.shape[1])).sum(axis=1),
            p.argmax(axis=1),
            p[:, :250].sum(axis=1),
            np.mean(np.diff(np.signbit(frames)), axis=1),
        ]
    )


def cluster(bank, x):
    center = bank.mean(axis=0)
    scale = np.maximum(bank.std(axis=0), [1, 1, 0.05, 100, 100, 0.02, 0.02])
    r = (bank - center) / scale
    centroids = r[[np.argmin(r[:, 0]), np.argmax(r[:, 0])]].copy()
    for _ in range(25):
        labels = cdist(r, centroids).argmin(axis=1)
        updated = np.stack(
            [r[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i] for i in range(2)]
        )
        if np.allclose(updated, centroids):
            break
        centroids = updated
    radius = max(1.0, float(cdist(r, centroids).min(axis=1).max()))
    distances = cdist((x - center) / scale, centroids)
    return np.where(distances.min(axis=1) > radius, -1, distances.argmin(axis=1))


def rule(x):
    return np.select([x[:, 0] < -65, x[:, 1] >= 3, x[:, 1] <= -3], [-1, 1, 2], default=0)


def condition(states, idx, env):
    # Match query state histograms to the three nearest healthy profiles.
    hist = np.stack([(states == i).mean(axis=1) for i in range(3)], axis=1)
    unknown = (states < 0).any(axis=1)
    changed = (
        (states[:, 1:] != states[:, :-1]) & (states[:, 1:] >= 0) & (states[:, :-1] >= 0)
    ).any(axis=1)
    d = cdist(hist[:208], hist[idx], "cityblock")
    d[:, unknown[idx]] = np.inf
    nearest = np.argsort(d, axis=1, kind="stable")[:, :3]
    use = (~unknown[:208]) & (np.count_nonzero(~unknown[idx]) >= 3) & (d.min(axis=1) <= 0.4)
    ref = np.median(env[idx[nearest]], axis=1)
    ref[~use] = np.median(env[idx], axis=0)
    return (abs(env[:208] - ref).mean(axis=1), unknown[:208], changed[:208], use)


def main():
    start = time.perf_counter()
    units = load_features()
    y = np.stack([b["labels"] for b in units])
    methods = {"rule": [], "kmeans": []}
    sample = {}
    for name, b in zip(UNITS, units, strict=True):
        env = b["10_envelope"].astype(float)
        paths = b["paths"]
        keys = np.unique(np.r_[np.arange(208), b["banks"][:, :5].ravel()])
        assert b["banks"][:, :5].min() >= 208
        values = np.zeros((len(paths), 10, 7))
        for i in keys:
            values[i] = windows(load(paths[i]))
        for d, bank in enumerate(b["banks"]):
            idx = bank[:5]
            assert len(set(idx)) == 5
            for method in methods:
                flat = values.reshape(-1, 7)
                states = (
                    rule(flat) if method == "rule" else cluster(values[idx].reshape(-1, 7), flat)
                ).reshape(len(paths), 10)
                methods[method].append(condition(states, idx, env))
                if d == 0:
                    sample.setdefault(name, {})[method] = states[:3].tolist()
        print(name, flush=True)
    with np.load(".cache/v41/scores.npz") as a:
        assert np.array_equal(y, a["y"])
        results = {"M0": assess(y, a["M0"], detail=True)}
    for method, rows in methods.items():
        scores, unknown, changes, use = [
            np.stack(v).reshape(6, 5, 208) for v in zip(*rows, strict=True)
        ]
        stats = assess(y, scores, detail=True)
        alerts = scores >= np.array(stats["thresholds"])[:, None, None]
        labels = np.broadcast_to(y[:, None, :], scores.shape)
        stats.update(
            unknown=float(unknown.mean()),
            transition=float(changes.mean()),
            state_matched=float(use.mean()),
            score_coverage=1.0,
            abstention=0.0,
        )
        for group, mask in [("changes", changes), ("unrecognized", unknown), ("matched", use)]:
            stats[group] = {}
            for label in [0, 1]:
                flags = alerts[mask & (labels == label)]
                stats[group][label] = dict(
                    n=flags.size, alert_rate=float(flags.mean()) if flags.size else None
                )
        results[method] = stats
        print(method, stats)
    record = dict(
        experiment_id=["V41-E016", "V41-E017"],
        agent=6,
        hypothesis="Matching acoustic regimes reduces false alarms.",
        baseline="M0",
        configuration="one second windows, rule vs two-means",
        git_commit="12878d1",
        dataset_version="MIMII 6 dB attempt4",
        split="six development units",
        enrollment="K5 five draws",
        seed="deterministic low/high RMS initialization",
        training="50 reference windows per draw, no query labels",
        scoring="nearest three histogram references, fallback M0",
        threshold="other five units 5% FPR",
        metrics=results,
        timelines=sample,
        runtime_s=time.perf_counter() - start,
        memory_mb=None,
        failures="No operating labels. Ten-second contexts only.",
        recommendation="Collect timestamped state annotations before deployment.",
        reproduction="uv run python -m experiments.v41.states",
        artifacts=["experiments/v41/states.json", "docs/v41/states.md"],
    )
    Path(record["artifacts"][0]).write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
