"""Match the bank size and retain the exact previous target draws and scoring."""

import csv
from pathlib import Path

import numpy as np
from personal_folds import mel
from report import boot
from scipy.spatial.distance import cdist
from screen import FOLDS, roles
from sklearn.metrics import roc_auc_score

dest = Path("experiments/phase-2")


def compare(machine, target):
    train, _, tests = roles(machine, target)
    raw = np.stack([mel(p) for p in train])
    mu = raw.mean((0, 2), dtype=np.float64).astype("f")[:, None]
    sd = raw.std((0, 2), dtype=np.float64).clip(0.001).astype("f")[:, None]

    def vectors(paths):
        return np.stack([((mel(p) - mu) / sd).mean(1) for p in paths])

    x = vectors(tests)
    y = np.array(list(tests.values()))

    def score(bank):
        if len(set(bank)) != 10 or set(bank) & set(tests):
            raise ValueError("Invalid reference bank")
        return np.sort(cdist(x, vectors(bank)))[:, :3].mean(1)

    with FOLDS.open() as f:
        pool = [
            r
            for r in csv.DictReader(f)
            if r["role"] == "enroll"
            and r["machine_type"] == machine
            and r["target"] == target
            and int(r["rank"]) < 10
            and r["label"] == "normal"
        ]
    with (dest / "personal-folds.csv").open() as f:
        expected = {
            int(r["draw"]): float(r["auc"])
            for r in csv.DictReader(f)
            if r["machine"] == machine and r["target"] == target and r["enrolled"] == "10"
        }
    source = []
    personal = []
    diff = []
    for draw in range(5):
        rng = np.random.default_rng(42 + draw)
        bank = [
            p
            for offset in (0, 32)
            for p in rng.choice(train[offset : offset + 32], 5, replace=False)
        ]
        a = score(bank)
        b = score([r["path"] for r in pool if int(r["draw"]) == draw])
        source.append(roc_auc_score(y, a))
        personal.append(roc_auc_score(y, b))
        np.testing.assert_allclose(personal[-1], expected[draw])
        diff.append(boot(y, b, 42) - boot(y, a, 42))
    lo, hi = np.quantile(np.mean(diff, axis=0), [0.025, 0.975])
    return [
        machine,
        target,
        np.mean(source),
        np.mean(personal),
        np.mean(personal) - np.mean(source),
        lo,
        hi,
        *source,
    ]


if __name__ == "__main__":
    rows = [compare(m, t) for m in ("fan", "pump") for t in ("id_00", "id_02", "id_04")]
    with (dest / "matched-banks.csv").open("w", newline="") as f:
        csv.writer(f).writerows(
            [
                [
                    "machine",
                    "target",
                    "source10",
                    "personal10",
                    "delta",
                    "low",
                    "high",
                    *[f"source_draw_{i}" for i in range(5)],
                ],
                *rows,
            ]
        )
