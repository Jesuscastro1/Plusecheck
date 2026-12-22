"""Frozen development-only sanity floors and historical screen inventory."""

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from full_source import fold
from matrix import cached, jobs, location
from screen import OUT, ROOT, FeatureConfig
from sklearn.metrics import roc_auc_score

DEST = Path("experiments/phase-2.1")


def reduce_map(x):
    a = x.reshape(len(x), -1)
    k = int(np.ceil(a.shape[1] * 0.05))
    return np.stack(
        [a.mean(1), np.partition(a, -k)[:, -k:].mean(1), np.percentile(a, 95, axis=1)], 1
    )


def main():
    with (DEST / "screen.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "machine", "unit", "seed", "short", "full", "defect"])
        for j in jobs():
            p = OUT / "{}_{}_{}_{}".format(*j) / "result.json"
            q = location(j) / "result.json"
            if p.exists():
                w.writerow(
                    [
                        j[0],
                        j[1],
                        j[2],
                        j[3],
                        json.loads(p.read_text())["auc"],
                        json.loads(q.read_text())["auc"] if q.exists() else "",
                        "none confirmed",
                    ]
                )
    cfg = FeatureConfig(n_mels=64)
    with (DEST / "floor.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["machine", "unit", "index", "label", "rms", "mad_mean", "mad_top5", "mad_p95"])
        for key, m, u, s in jobs():
            if key != "V2" or s != 42:
                continue
            train, _, tests = fold(m, u)
            x = np.stack([cached(p, cfg) for p in train])
            med = np.median(x, axis=(0, 2))[:, None]
            mad = np.maximum(np.median(abs(x - med), axis=(0, 2))[:, None], 1e-6)
            z = abs(np.stack([cached(p, cfg) for p in tests]) - med) / mad
            rms = [np.sqrt(np.mean(sf.read(ROOT / p, always_2d=True)[0][:, 0] ** 2)) for p in tests]
            scores = np.column_stack([rms, reduce_map(z)])
            print(m, u, [roc_auc_score(list(tests.values()), v) for v in scores.T])
            for i, y in enumerate(tests.values()):
                w.writerow([m, u, i, y, *scores[i]])


if __name__ == "__main__":
    main()
