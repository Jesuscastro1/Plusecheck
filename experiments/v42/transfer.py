"""Fixed exploratory models, with no target-query fitting or label selection."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from .baseline import embeddings
from .common import ROOT, banks, dataset
from .compare import gates
from .evaluate import evaluate, paired


def normalize(x):
    length = np.linalg.norm(x, axis=1, keepdims=True)
    if x.ndim != 2 or not np.isfinite(length).all() or (length == 0).any():
        raise ValueError("Invalid embedding")
    return x / length


def fewshot(q, ref):
    # One-class kernel ridge regression toward one on five healthy examples.
    def kernel(x):
        return np.exp(-cdist(x, ref, "sqeuclidean"))

    weights = np.linalg.solve(kernel(ref) + 0.1 * np.eye(len(ref)), np.ones(len(ref)))
    return 1 - kernel(q) @ weights


def student(x, teacher, target):
    # Dual ridge regression from log spectra to unit-length teacher features.
    mean = x.mean(axis=0)
    x = x - mean
    gram = x @ x.T
    ridge = np.trace(gram) / len(x)
    if ridge <= 0:
        raise ValueError("No source variation")
    coef = np.linalg.solve(gram + ridge * np.eye(len(x)), teacher - teacher.mean(axis=0))
    return (target - mean) @ x.T @ coef


def build(data, vectors, n):
    ids = [banks(b, n) for b in data]
    spectra = [b["10_welch"].astype(float) for b in data]
    scores = {k: np.empty((6, n, 208)) for k in ("teacher_mean", "fewshot", "student")}
    for i, v in enumerate(vectors):
        for d, idx in enumerate(ids[i]):
            scores["teacher_mean"][i, d] = cdist(v[:208], v[idx], "sqeuclidean").mean(axis=1)
            scores["fewshot"][i, d] = fewshot(v[:208], v[idx])
            # Per-unit support only, so every calibration unit uses the same rule.
            z = student(spectra[i][idx], v[idx], spectra[i][:208])
            scores["student"][i, d] = np.linalg.norm(z, axis=1)
    return scores


def main():
    data, y = dataset()
    vec = [normalize(v) for v in embeddings(data)]
    if len({v.shape[1] for v in vec}) != 1:
        raise ValueError("Embedding dimensions differ")
    results = {}
    for n in (5, 30, 100):
        scores = build(data, vec, n)
        np.savez(ROOT / f"transfer{n}.npz", **scores)
        with np.load(ROOT / f"baseline{n}.npz") as z:
            control = evaluate(y, z["M12"])
        results[n] = {}
        for key, cube in scores.items():
            r = evaluate(y, cube)
            m = r["macro"]
            results[n][key] = r | dict(gates=gates(m), paired_vs_M12=paired(control, r))
            print(n, key, *(round(m[k], 4) for k in ("auc", "worst_auc", "fpr", "fnr")), flush=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
