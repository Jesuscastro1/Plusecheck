"""Fixed query-side dB shifts. Calibrate on unchanged source units only."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .common import ROOT, banks, dataset
from .evaluate import evaluate


def score(e, w, idx, shift, center):
    def prepared(x):
        a = x.astype(float)
        a[:208] += shift
        return a - np.median(a, axis=1, keepdims=True) if center else a

    env, power = prepared(e), prepared(w)
    delta = abs(env - np.median(env[idx], axis=0)).mean(axis=1)
    nearest = cdist(power[:208], power[idx], "cityblock").min(axis=1) / power.shape[1]
    return (delta[:208] + nearest - np.median(delta[idx])) / 2


def outer(clean, shifted):
    folds = np.repeat(clean[None], len(clean), axis=0)
    for i, rows in enumerate(shifted):
        folds[i, i] = rows
    return folds


def main():
    data, y = dataset()
    results = {}
    for center in (False, True):
        for shift in (0, -6, 6):
            cube = np.array(
                [
                    [score(b["10_envelope"], b["10_welch"], idx, shift, center) for idx in banks(b)]
                    for b in data
                ]
            )
            if shift == 0:
                clean = cube
                if not center:
                    with np.load(ROOT / "baseline5.npz") as z:
                        np.testing.assert_allclose(clean, z["M12"], atol=1e-10)
            if center:
                np.testing.assert_allclose(clean, cube, atol=1e-10)
            key = f"{'centered' if center else 'M12'}_{shift:+d}"
            result = evaluate(y, outer(clean, cube))
            results[key] = result
            print(key, *(round(result["macro"][k], 4) for k in ("auc", "worst_auc", "fpr", "fnr")))
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
