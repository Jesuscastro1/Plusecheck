"""Rebuild five-reference baselines from the verified V4.1 caches."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from tools.research.v41_metric import CACHE, compare, fit_metric

from .common import ROOT, banks, dataset

BEATS = "96b5c2d49454172c44d61f5d16676abd771c58123f8c2427e3fca873a77224ed"


def embeddings(data):
    if hashlib.sha256(CACHE.read_bytes()).hexdigest() != BEATS:
        raise ValueError("Unverified embedding cache")
    with np.load(CACHE, allow_pickle=False) as z:
        lookup = dict(zip(z["paths"], z["emb"].astype(float), strict=True))
        if len(lookup) != len(z["paths"]):
            raise ValueError("Repeated embedding source")
    return [np.stack([lookup[k] for k in b["paths"]]) for b in data]


def build(data, vec, n):
    ids = [banks(b, n) for b in data]
    result = {}
    for i, b in enumerate(data):
        e = b["10_envelope"].astype(float)
        w = b["10_welch"].astype(float)
        for d, idx in enumerate(ids[i]):
            ref = e[idx]
            med = np.median(ref, axis=0)
            delta = abs(e[:208] - med)
            raw = delta.mean(axis=1)
            spread = np.median(abs(ref - med), axis=0)
            nn = cdist(w[:208], w[idx], "cityblock").min(axis=1) / w.shape[1]
            offset = np.median(abs(ref - med).mean(axis=1))
            weights = fit_metric(
                [vec[j][ids[j][d]] for j in range(i // 3 * 3, i // 3 * 3 + 3) if j != i]
            )
            scores = compare(vec[i][:208], vec[i][idx], weights)
            scores.update(
                M0=raw,
                M12=0.5 * (raw + nn - offset),
                M1=(delta / np.maximum(1.0, 1.4826 * spread)).mean(axis=1),
                fusion=raw / 10 + 10 * scores["knn1"],
                welch=nn,
            )
            for name, a in scores.items():
                result.setdefault(name, []).append(a)
    return {k: np.array(v).reshape(6, n, 208) for k, v in result.items()}


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    data, y = dataset()
    vec = embeddings(data)
    times = {}
    for n in (5, 30, 100):
        start = time.perf_counter()
        scores = build(data, vec, n)
        if n == 5:
            with np.load(".cache/v41/scores.npz") as z:
                np.testing.assert_array_equal(z["y"], y)
                for k in ("M0", "M1", "M12"):
                    np.testing.assert_allclose(scores[k], z[k], rtol=1e-6, atol=1e-6)
        np.savez(ROOT / f"baseline{n}.npz", **scores)
        times[n] = time.perf_counter() - start
    Path(__file__).with_suffix(".json").write_text(json.dumps(times, indent=2) + "\n")
    print(times)


if __name__ == "__main__":
    main()
