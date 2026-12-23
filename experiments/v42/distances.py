"""Healthy-reference-only distance ablations. No evaluation labels are read."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from experiments.v41.study import load_features

LAMBDAS = (0, 0.1, 0.25, 0.5, 0.75, 1)
ROOT = Path(".cache/v42")
FLAGSHIP = "D_shrink50"


def whiten(delta, factors, floor=1.0):
    """Compute RMS Mahalanobis via an SPD solve of reference rank only."""
    if floor < 1 or not np.isfinite(floor):
        raise ValueError("At least one squared dB of regularization required")
    gram = factors @ factors.T + floor * np.eye(len(factors))
    cross = delta @ factors.T
    correction = solve(gram, cross.T, assume_a="pos").T
    residual = delta - correction @ factors
    return np.sqrt(
        (np.sum(residual**2, axis=1) / floor + np.sum(correction**2, axis=1)) / delta.shape[1]
    )


def methods(b, idx, residuals, i):
    e = b["10_envelope"].astype(float)
    x, r = e[:208], e[idx]
    center = r.mean(axis=0)
    delta = x - center
    med = np.median(r, axis=0)
    mad = np.median(abs(r - med), axis=0)
    other = np.delete(residuals, i, axis=0).reshape(-1, e.shape[1])
    source = other / np.sqrt(20)
    personal = residuals[i] / 2
    pop_mad = np.median(abs(other - np.median(other, axis=0)), axis=0)
    out = dict(
        D_euclidean=np.sqrt(np.mean(delta**2, axis=1)),
        D_cosine=cdist(x, center[None, :], "cosine").ravel(),
        D_cityblock=abs(delta).mean(axis=1),
        D_mad=np.mean(abs(x - med) / np.maximum(1, 1.4826 * mad), axis=1),
        D_diagonal=np.sqrt(np.mean(delta**2 / (1 + r.var(axis=0)), axis=1)),
        D_robust=np.mean(abs(x - med) / np.sqrt(1 + 1.4826**2 * (mad**2 + pop_mad**2) / 2), axis=1),
    )
    for weight in LAMBDAS:
        factors = np.vstack([np.sqrt(weight) * personal, np.sqrt(1 - weight) * source])
        out[f"D_shrink{round(weight * 100)}"] = whiten(delta, factors)
    # OAS as in the sklearn estimator on four orthogonal residual contrasts.
    dim = r.shape[1]
    trace = np.sum(personal**2)
    alpha = np.sum((personal @ personal.T) ** 2) / dim**2
    mu = trace / dim
    denom = 5 * (alpha - mu**2 / dim)
    shrink = 1 if denom <= 0 else min(1, (alpha + mu**2) / denom)
    out["D_oas"] = whiten(delta, personal * np.sqrt(1 - shrink), 1 + shrink * mu)
    w = b["10_welch"].astype(float)
    z = cdist(w[:208], w[idx], "cityblock") / w.shape[1]
    ranked = np.sort(z, axis=1)
    st = b["10_state"]
    near = cdist(st[:208], st[idx], "cityblock").argsort(axis=1, kind="stable")[:, :2]
    out.update(
        W_first=ranked[:, 0],
        W_two=ranked[:, :2].mean(axis=1),
        W_three=ranked[:, :3].mean(axis=1),
        W_median=ranked[:, 2],
        W_soft=np.log(5) - logsumexp(-z, axis=1),
        W_state=np.take_along_axis(z, near, axis=1).min(axis=1),
        W_prototype=np.mean(abs(w[:208] - np.median(w[idx], axis=0)), axis=1),
    )
    return out


def residuals_for(data, ids):
    values = np.stack([b["10_envelope"][idx] for b, idx in zip(data, ids, strict=True)]).astype(
        float
    )
    return values - values.mean(axis=1, keepdims=True)


def run(data, draws):
    from experiments.v42.common import banks

    start = time.perf_counter()
    idx = np.stack([banks(b, draws) for b in data])
    if idx.shape != (6, draws, 5) or idx.min() < 208 or (np.diff(np.sort(idx), axis=2) == 0).any():
        raise ValueError("Unexpected enrollment bank")
    scores = {}
    stress = []
    for d in range(draws):
        centered = residuals_for(data, idx[:, d])
        for i, b in enumerate(data):
            chosen = idx[i, d]
            pred = methods(b, chosen, centered, i)
            for k, v in pred.items():
                if k not in scores:
                    scores[k] = np.empty((6, draws, 208))
                scores[k][i, d] = v
            if draws == 5:
                # Modify references only, simulating +6 dB gain on one/two clips.
                for n in (1, 2):
                    changed = dict(b)
                    for column in ("10_envelope", "10_welch"):
                        changed[column] = b[column].copy()
                        changed[column][chosen[:n]] += 6
                    changed_data = list(data)
                    changed_data[i] = changed
                    shifted = methods(changed, chosen, residuals_for(changed_data, idx[:, d]), i)
                    stress.append(
                        (n, {k: float(np.median(abs(v - pred[k]))) for k, v in shifted.items()})
                    )
    if not all(np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Nonfinite score")
    path = ROOT / f"distances{draws}.npz"
    np.savez(path, **scores)
    return dict(
        draws=draws,
        methods=list(scores),
        artifact=str(path),
        runtime_s=time.perf_counter() - start,
        bank_sha256=hashlib.sha256(idx.tobytes()).hexdigest(),
        gain_shift={
            str(n): {k: np.mean([v[k] for count, v in stress if count == n]) for k in scores}
            for n in (1, 2)
        }
        if stress
        else {},
    )


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    data = load_features()
    record = dict(
        agent=3,
        track="healthy-only",
        flagship=FLAGSHIP,
        hypothesis="Pooled within-machine covariance stabilizes five-shot estimation",
        dataset="six MIMII development units only",
        training="no query fitting",
        reproduction="uv run python -m experiments.v42.distances",
        runs=[],
    )
    with threadpool_limits(1):
        for draws in (5, 30, 100):
            row = run(data, draws)
            print(draws, row["runtime_s"], flush=True)
            record["runs"].append(row)
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
