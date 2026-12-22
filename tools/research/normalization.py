"""Single-factor changes to 64-band nearest-neighbor detection."""

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import normalize
from scipy.spatial.distance import cdist
from screen import FOLDS, ROOT, roles
from sklearn.metrics import roc_auc_score

BASE = Path("experiments/phase-2")


@lru_cache(maxsize=1024)
def pair(path):
    audio, sr = load_wav(ROOT / path)
    if sr != 16000:
        raise ValueError("Unexpected sample rate")
    x = normalize(audio)
    return log_mel(x), log_mel(x * (0.1 / max(x.std(), 1e-8)))


def fold(machine, target, controls):
    train, _, test = roles(machine, target)
    with FOLDS.open() as f:
        pool = [
            r
            for r in csv.DictReader(f)
            if r["machine_type"] == machine
            and r["target"] == target
            and r["role"] == "enroll"
            and int(r["rank"]) < 10
        ]
    if any(
        r["label"] != "normal" or r["path"].split("/")[2] != target or r["path"] in test
        for r in pool
    ):
        raise ValueError("Enrollment leakage")
    if any(p.split("/")[2] == target for p in train):
        raise ValueError("Source leakage")
    banks = [train]
    for i in range(5):
        rows = sorted((r for r in pool if int(r["draw"]) == i), key=lambda r: int(r["rank"]))
        bank = [r["path"] for r in rows]
        if len(set(bank)) != 10 or [int(r["rank"]) for r in rows] != list(range(10)):
            raise ValueError("Invalid enrollment")
        banks.append(bank)
    paths = train + list(test) + sorted({r["path"] for r in pool})
    ix = {p: j for j, p in enumerate(paths)}
    raw, rms = [np.stack(col) for col in zip(*(pair(p) for p in paths), strict=True)]
    for method in ("per_bin", "global", "center", "robust", "rms"):
        data = rms if method == "rms" else raw
        if method == "center":
            data = data - data.mean((1, 2), keepdims=True)
        source = data[: len(train)]
        axes = (0, 1, 2) if method == "global" else (0, 2)
        if method == "robust":
            mu = np.median(source, axis=axes, keepdims=True)
            sd = 1.4826 * np.median(abs(source - mu), axis=axes, keepdims=True)
        else:
            mu = source.mean(axes, dtype=np.float64, keepdims=True).astype("f")
            sd = source.std(axes, dtype=np.float64, keepdims=True).astype("f")
        features = ((data - mu) / sd.clip(0.001)).mean(2)
        for j, bank in enumerate(banks):
            distances = cdist(features[[ix[p] for p in test]], features[[ix[p] for p in bank]])
            scores = np.sort(distances)[:, :3].mean(1)
            y = list(test.values())
            auc = roc_auc_score(y, scores)
            pauc = roc_auc_score(y, scores, max_fpr=0.1)
            key = machine, target, str(j - 1) if j else ""
            control = controls[key]
            if method == "per_bin":
                np.testing.assert_allclose([auc, pauc], control, atol=1e-8)
            yield [
                machine,
                target,
                method,
                10 if j else 0,
                key[-1],
                auc,
                pauc,
                auc - control[0],
                pauc - control[1],
            ]


if __name__ == "__main__":
    with (BASE / "personal-folds.csv").open() as f:
        controls = {
            (r["machine"], r["target"], r["draw"]): (float(r["auc"]), float(r["pauc_10"]))
            for r in csv.DictReader(f)
            if r["enrolled"] != "5"
        }
    results = [
        r
        for m in ("fan", "pump")
        for t in ("id_00", "id_02", "id_04")
        for r in fold(m, t, controls)
    ]
    with (BASE / "normalization.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(
            [
                [
                    "machine",
                    "target",
                    "method",
                    "enrolled",
                    "draw",
                    "auc",
                    "pauc_10",
                    "delta_auc",
                    "delta_pauc",
                ],
                *results,
            ]
        )
    for method, k in dict.fromkeys(tuple(r[2:4]) for r in results):
        a = np.array([r[5:] for r in results if r[2:4] == [method, k]]).reshape(6, -1, 4).mean(1)
        print(method, k, a[:, 0].round(4), a.mean(0).round(5))
