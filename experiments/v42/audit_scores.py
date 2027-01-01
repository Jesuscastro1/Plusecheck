"""Replay saved decisions and AUC independently via Mann-Whitney ranks."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .common import ROOT, UNITS, dataset
from .compare import SOURCES


def check(cube, y, record):
    if not np.isfinite(cube).all():
        raise ValueError("Nonfinite score")
    metrics = []
    counts = []
    for i, name in enumerate(UNITS):
        fold = cube[i] if cube.ndim == 4 else cube
        source = np.concatenate([a[:, y[j] == 0].ravel() for j, a in enumerate(fold) if j != i])
        pos = len(source) - len(source) // 20 - 1
        pred = fold[i] > np.partition(source, pos)[pos]
        faults = y[i] == 1
        tp = pred[:, faults].sum(axis=1)
        fp = pred[:, ~faults].sum(axis=1)
        confusion = np.stack([108 - fp, fp, 100 - tp, tp], axis=1)
        counts.append(confusion)
        ranks = rankdata(fold[i], axis=1)
        auc = (ranks[:, faults].sum(axis=1).mean() - 5050) / 10800
        unit = record["units"][name]
        np.testing.assert_array_equal(confusion.sum(axis=0), np.ravel(unit["confusion"]))
        row = [auc, fp.mean() / 108, 1 - tp.mean() / 100]
        np.testing.assert_allclose(
            row, [unit[k] for k in ("auc", "fpr", "fnr")], atol=1e-12, rtol=0
        )
        metrics.append(row)
    m = record["macro"]
    np.testing.assert_allclose(
        np.mean(metrics, axis=0), [m[k] for k in ("auc", "fpr", "fnr")], atol=1e-12, rtol=0
    )
    return np.array(counts)


def main():
    _, y = dataset()
    for report, sources in [("comparison", SOURCES), ("transfer", ("transfer",))]:
        results = json.loads(Path(__file__).with_name(report + ".json").read_text())
        for n, records in results.items():
            counts = {}
            for src in sources:
                with np.load(ROOT / f"{src}{n}.npz") as z:
                    for key in z.files:
                        name = key if report == "transfer" else f"{src}:{key}"
                        counts[name] = check(z[key].astype(float), y, records[name])
            if counts.keys() != records.keys():
                raise ValueError("Missing scores")
            np.savez_compressed(ROOT / f"{report}_counts{n}.npz", **counts)
            print(report, n, len(counts), flush=True)


if __name__ == "__main__":
    main()
