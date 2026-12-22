"""Compare valid-frame and historical aggregation without changing fitted weights."""

import csv
from pathlib import Path

import numpy as np
import torch
from listen import Detector
from pulsecheck_dsp.windows import patches
from pulsecheck_ml import localization as loc
from screen import OUT, feature, roles
from sklearn.metrics import roc_auc_score


@torch.inference_mode()
def compare(key, machine):
    d = Detector(key, machine)
    tests = roles(machine, "id_04")[2]
    with (OUT / f"{key}_{machine}_id_04_42" / "scores.csv").open() as f:
        original = {r["path"]: float(r["mean"]) for r in csv.DictReader(f)}
    results = []
    for path in tests:
        x = (feature(path, d.cfg) - d.mu) / d.sd
        b, starts = patches(x)
        y = d.net(torch.from_numpy(b)[:, None]).numpy()[:, 0]
        res, pe = loc.extract_residual_map(b, y, starts, x.shape[1])
        legacy = float(np.mean((y - b) ** 2))
        np.testing.assert_allclose(legacy, original[path], rtol=1e-4)
        results.append(
            dict(legacy=legacy, merged=float(res.mean()), **loc.score_recording(res, pe, d.ref))
        )
    with (OUT / f"valid-{key}-{machine}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["path", *results[0]])
        w.writeheader()
        for p, r in zip(tests, results, strict=True):
            w.writerow(dict(path=p, **r))
    for method in results[0]:
        s = np.array([r[method] for r in results])
        yield [
            key,
            machine,
            method,
            roc_auc_score(list(tests.values()), s),
            roc_auc_score(list(tests.values()), s, max_fpr=0.1),
            np.mean(abs(s - np.array([original[p] for p in tests]))),
        ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    with Path("experiments/phase-2/scoring.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "machine", "method", "auc", "pauc", "mean_abs_change"])
        for k in ["V2", "V3.1"]:
            for m in ["fan", "pump"]:
                writer.writerows(compare(k, m))
