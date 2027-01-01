"""Matched enrollment-only medoids vs random five and fifteen. No target label selection."""

import json

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from experiments.v41.cache import UNITS
from experiments.v42.common import SEED, banks, dataset
from experiments.v42.evaluate import evaluate, paired

from .study import OUT


def medoids(state, idx):
    d = cdist(state[idx], state[idx], "cityblock")
    selected = []
    nearest = np.full(len(idx), np.inf)
    for _ in range(5):
        loss = np.minimum(nearest[:, None], d).sum(0)
        loss[selected] = np.inf
        k = loss.argmin()
        selected.append(k)
        nearest = np.minimum(nearest, d[:, k])
    return idx[selected]


def run():
    data, y = dataset()
    output = {}
    for draws in (5, 30, 100):
        scores = {name: [] for name in ("five", "fifteen", "medoids")}
        for b in data:
            pool = np.unique(b["banks"])
            five = banks(b, draws)
            full = (
                b["banks"]
                if draws == 5
                else np.stack(
                    [
                        np.r_[
                            f,
                            np.random.default_rng(SEED + 100 + d).choice(
                                np.setdiff1d(pool, f), 10, replace=False
                            ),
                        ]
                        for d, f in enumerate(five)
                    ]
                )
            )
            state = b["10_state"]
            for name, refs in zip(
                scores, [five, full, [medoids(state, f) for f in full]], strict=True
            ):
                dist = []
                for key in ("10_envelope", "10_welch"):
                    x = b[key]
                    dist.append(
                        np.stack([abs(x[:208] - np.median(x[r], axis=0)).mean(1) for r in refs])
                    )
                scores[name].append(np.mean(dist, axis=0))
        result = {}
        for name, rows in scores.items():
            s = np.stack(rows)
            r = evaluate(y, s)
            if name != "five":
                r["paired"] = paired(result["five"], r)
            result[name] = r
            if draws == 100:
                for i, u in enumerate(UNITS):
                    b = data[i]
                    a = s[i] >= r["units"][u]["threshold"]
                    rates = a[:, y[i] == 1].mean(1)
                    extras = dict(recall_range=[float(rates.min()), float(rates.max())])
                    if name == "five":
                        ref = banks(b, 100)
                        levels = b["10_level"][ref]
                        diversity = b["10_state"][ref].std(1).mean(1)
                        extras["spearman"] = [
                            float(spearmanr(rates, z).statistic)
                            if np.ptp(rates) > 0 and np.ptp(z) > 0
                            else None
                            for z in (levels.mean(1), levels.std(1), diversity)
                        ]
                        extras["groups"] = {}
                        for label, mask in {
                            "missed": (y[i] == 1) & (a.mean(0) < 0.2),
                            "caught": (y[i] == 1) & (a.mean(0) > 0.8),
                            "high_normal": (y[i] == 0)
                            & (s[i].mean(0) >= np.quantile(s[i].mean(0)[y[i] == 0], 0.9)),
                        }.items():
                            idx = np.flatnonzero(mask)
                            extras["groups"][label] = (
                                [
                                    len(idx),
                                    float(b["10_level"][idx].mean()),
                                    float(np.median(b["10_envelope"][idx].argmax(1) + 1)),
                                ]
                                if len(idx)
                                else [0, None, None]
                            )
                    r["units"][u].update(extras)
        output[draws] = result
    (OUT / "banks.json").write_text(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    run()
