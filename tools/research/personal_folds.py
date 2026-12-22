"""Evaluate 64-band mean spectra against frozen source or personal banks."""

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.pipeline import features_from_wav
from scipy.spatial.distance import cdist
from screen import FOLDS, ROOT, roles
from sklearn.metrics import roc_auc_score


@lru_cache(maxsize=512)
def mel(path):
    return features_from_wav(ROOT / path, FeatureConfig(n_mels=64))


def fold(machine, target):
    train, val, test = roles(machine, target)
    with FOLDS.open() as f:
        pool = [
            r
            for r in csv.DictReader(f)
            if r["machine_type"] == machine and r["target"] == target and r["role"] == "enroll"
        ]
    if any(
        r["label"] != "normal" or r["path"].split("/")[2] != target or r["path"] in test
        for r in pool
    ):
        raise ValueError("Enrollment leakage")
    if set(train + val) & set(test) or any(p.split("/")[2] == target for p in train + val):
        raise ValueError("Source leakage")
    raw = np.stack([mel(p) for p in train])
    mu = raw.mean((0, 2), dtype=np.float64).astype("f")[:, None]
    sd = raw.std((0, 2), dtype=np.float64).clip(0.001).astype("f")[:, None]

    def vectors(paths):
        return np.stack([((mel(p) - mu) / sd).mean(1) for p in paths])

    x = vectors(test)
    y = list(test.values())
    for size in (0, 5, 10):
        for draw in range(5 if size else 1):
            bank = train
            if size:
                rows = sorted(
                    (r for r in pool if int(r["draw"]) == draw and int(r["rank"]) < size),
                    key=lambda r: int(r["rank"]),
                )
                bank = [r["path"] for r in rows]
                if len(set(bank)) != size or [int(r["rank"]) for r in rows] != list(range(size)):
                    raise ValueError("Invalid draw")
            scores = np.sort(cdist(x, vectors(bank)))[:, :3].mean(1)
            auc = roc_auc_score(y, scores)
            if not size:
                control = auc
            yield [
                machine,
                target,
                size,
                draw if size else "",
                auc,
                roc_auc_score(y, scores, max_fpr=0.1),
                auc - control,
            ]


if __name__ == "__main__":
    results = [
        r
        for machine in ("fan", "pump")
        for target in ("id_00", "id_02", "id_04")
        for r in fold(machine, target)
    ]
    with Path("experiments/phase-2/personal-folds.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(
            [["machine", "target", "enrolled", "draw", "auc", "pauc_10", "delta_auc"], *results]
        )
    for m, t, k in dict.fromkeys(tuple(r[:3]) for r in results):
        a = np.array([r[4:] for r in results if r[:3] == [m, t, k]])
        print(m, t, k, a.mean(0).round(5), round(a[:, 0].min(), 5), round(a[:, 0].max(), 5))
