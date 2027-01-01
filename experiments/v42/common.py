"""V4.2 development data contract. Larger scores indicate stronger anomalies."""

from pathlib import Path

import numpy as np

from experiments.v41.cache import UNITS
from experiments.v41.study import load_features

ROOT = Path(".cache/v42")
SEED = 4100


def banks(b, draws=5):
    if draws not in (5, 30, 100):
        raise ValueError("Use frozen primary or secondary draws")
    primary = b["banks"]
    pool = np.unique(primary)
    if pool.min() < 208 or pool.max() >= len(b["paths"]):
        raise ValueError("Overlapping enrollment and queries")
    idx = (
        primary[:, :5]
        if draws == 5
        else np.array(
            [np.random.default_rng(SEED + d).choice(pool, 5, replace=False) for d in range(draws)]
        )
    )
    if idx.shape != (draws, 5) or any(len(set(row)) != 5 for row in idx):
        raise ValueError("Incomplete or duplicate reference bank")
    return idx


def dataset():
    data = load_features()
    paths = set()
    for u, b in zip(UNITS, data, strict=True):
        p = b["paths"].tolist()
        if len(p) != len(set(p)) or paths.intersection(p) or any("/" + u + "/" not in s for s in p):
            raise ValueError("Duplicate or incorrect unit")
        paths.update(p)
        if not np.array_equal(b["labels"], [int("/abnormal/" in s) for s in p[:208]]):
            raise ValueError("Inconsistent labels")
        if any("/normal/" not in s for s in p[208:]):
            raise ValueError("Invalid reference")
        banks(b)
    return data, np.stack([b["labels"] for b in data])
