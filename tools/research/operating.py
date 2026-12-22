"""Frozen 10% split-conformal operating point on development units only."""

import csv
from math import ceil
from pathlib import Path

import numpy as np
from personal_folds import mel
from scipy.spatial.distance import cdist
from scipy.stats import binomtest
from screen import FOLDS, roles
from sklearn.metrics import roc_auc_score

BASE = Path("experiments/phase-2")
ALPHA = 0.10


def rates(alerts):
    count = int(alerts.sum())
    ci = binomtest(count, len(alerts)).proportion_ci(confidence_level=0.95, method="exact")
    return count, count / len(alerts), ci.low, ci.high


def fold(machine, target, controls):
    train, _, test = roles(machine, target)
    with FOLDS.open() as f:
        pool = [
            r
            for r in csv.DictReader(f)
            if r["machine_type"] == machine and r["target"] == target and r["role"] == "enroll"
        ]
    with Path("ml/data/manifests/splits.csv").open() as f:
        split = {r["path"]: r for r in csv.DictReader(f)}
    if any(
        r["label"] != "normal"
        or split[r["path"]]["label"] != "normal"
        or split[r["path"]]["split"] != "train"
        or r["path"].split("/")[2] != target
        or r["path"] in test
        for r in pool
    ):
        raise ValueError("Enrollment leakage")
    if any(p.split("/")[2] == target for p in train) or any(
        split[p]["split"] != "test_seen" or p.split("/")[2] != target for p in test
    ):
        raise ValueError("Invalid split")
    raw = np.stack([mel(p) for p in train])
    mu = raw.mean((0, 2), dtype=np.float64).astype("f")[:, None]
    sd = raw.std((0, 2), dtype=np.float64).clip(0.001).astype("f")[:, None]

    def vectors(paths):
        return np.stack([((mel(p) - mu) / sd).mean(1) for p in paths])

    thresholds = []
    for draw in range(5):
        rows = sorted((r for r in pool if int(r["draw"]) == draw), key=lambda r: int(r["rank"]))
        bank = [r["path"] for r in rows]
        if len(set(bank)) != 50 or [int(r["rank"]) for r in rows] != list(range(50)):
            raise ValueError("Invalid ranked draw")
        refs = vectors(bank[:10])
        calibration = np.sort(cdist(vectors(bank[10:]), refs))[:, :3].mean(1)
        k = ceil((len(calibration) + 1) * (1 - ALPHA))
        thresholds.append((refs, np.sort(calibration)[k - 1]))
    x = vectors(test)
    y = np.array(list(test.values()))
    if (sum(y == 0), sum(y == 1)) != (108, 100):
        raise ValueError("Unexpected evaluation labels")
    for draw, (refs, threshold) in enumerate(thresholds):
        scores = np.sort(cdist(x, refs))[:, :3].mean(1)
        np.testing.assert_allclose(
            roc_auc_score(y, scores), controls[machine, target, draw], atol=1e-8
        )
        flags = scores > threshold
        yield [machine, target, draw, threshold, *rates(flags[y == 0]), *rates(flags[y == 1])]


if __name__ == "__main__":
    with (BASE / "personal-folds.csv").open() as f:
        controls = {
            (r["machine"], r["target"], int(r["draw"])): float(r["auc"])
            for r in csv.DictReader(f)
            if r["enrolled"] == "10"
        }
    results = [
        r
        for m in ("fan", "pump")
        for t in ("id_00", "id_02", "id_04")
        for r in fold(m, t, controls)
    ]
    with (BASE / "operating.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(
            [
                [
                    "machine",
                    "target",
                    "draw",
                    "threshold",
                    "fp",
                    "fpr",
                    "fpr_low",
                    "fpr_high",
                    "tp",
                    "sensitivity",
                    "sensitivity_low",
                    "sensitivity_high",
                ],
                *results,
            ]
        )
    for m, t in dict.fromkeys(tuple(r[:2]) for r in results):
        a = np.array([[r[5], r[9]] for r in results if r[:2] == [m, t]])
        print(m, t, a.mean(0).round(4), a.min(0).round(4), a.max(0).round(4), sum(a[:, 0] > 0.1))
