"""Matched development replay. Never fit with target queries."""

import json
import time
from pathlib import Path

import numpy as np

try:
    import psutil
except ImportError:
    psutil = None
from scipy.stats import rankdata

from experiments.v41.cache import UNITS
from experiments.v42 import baseline, calibration, ensemble
from experiments.v42 import evaluate as ev
from experiments.v42.common import banks, dataset

from .replay import CACHE, OUT


def check(y, s, metrics):
    for i, u in enumerate(UNITS):
        a = s[i] if s.ndim == 3 else s[i, i]
        r = metrics["units"][u]
        pos = y[i] == 1
        auc = ((rankdata(a, axis=1)[:, pos].sum(1) - 5050) / 10800).mean()
        pred = a >= r["threshold"]
        counts = np.bincount((2 * y[i].astype(int) + pred).ravel(), minlength=4)
        np.testing.assert_array_equal(counts, np.ravel(r["confusion"]))
        np.testing.assert_allclose(
            [auc, counts[1] / sum(counts[:2]), counts[2] / sum(counts[2:])],
            [r[k] for k in ("auc", "fpr", "fnr")],
            rtol=0,
            atol=1e-10,
        )


def transfer(y, s):
    result = s.copy()
    for i in range(6):
        global_t = ev.threshold(y, s, i, 0.04)
        local_t = ev.threshold(y, s, i, 0.04, True)
        result[i, i] -= (local_t - global_t) / 2
    return result


def stratified(data, y, s, n, by_level):
    # Frozen 1 dB gate on change from the enrollment bank, not a mode label.
    levels = []
    for b in data:
        db = b["10_level"]
        levels.append(abs(db[:208] - np.median(db[banks(b, n)], axis=1)[:, None]) > 1)
    shifted = s.copy()
    for i in range(6):
        src = [j for j in range(6) if j != i]
        default = ev.threshold(y, s, i, 0.05)
        if by_level:
            for flag in (False, True):
                pool = np.concatenate([s[i, j][(levels[j] == flag) & (y[j] == 0)] for j in src])
                if pool.size >= 100:
                    shifted[i, i][levels[i] == flag] -= ev.cutoff(pool, 0.05) - default
        else:
            thresholds = [ev.cutoff(s[i, j][:, y[j] == 0], 0.05) for j in src]
            shifted[i, i] -= np.median(thresholds) - default
    return shifted


def relative(data, n):
    out = []
    for b in data:
        w = b["10_welch"].astype(float)
        shape = w - np.median(w, axis=1, keepdims=True)
        out.append(
            [abs(shape[:208] - np.median(shape[ref], axis=0)).mean(1) for ref in banks(b, n)]
        )
    return np.array(out)


def run(data, y, vec, n):
    start = time.perf_counter()
    base = baseline.build(data, vec, n)
    cal = calibration.build(data, n)
    parts = [cal["C_M0_max"], cal["C_M12_max"], base["diagonal_mahalanobis"]]
    raw = ensemble.combine(y, parts)["mean"]
    old = json.loads(Path("experiments/v42/comparison.json").read_text())[str(n)]
    fusion = ensemble.combine(y, [*parts, relative(data, n)])["mean"]
    scores = {
        "M12": base["M12"],
        "C0": raw,
        "C1": raw,
        "C4": transfer(y, raw),
        "C7": transfer(y, fusion),
    }
    if n == 5:
        scores["C2"] = stratified(data, y, raw, n, True)
        scores["C5"] = stratified(data, y, raw, n, False)
        scores["C3"] = ensemble.combine(y, [cal["C_M0_ratio"], cal["C_M12_ratio"], parts[-1]])[
            "mean"
        ]
    results = {}
    for key, s in scores.items():
        r = ev.evaluate(y, s, budget=0.04 if key in ("C4", "C7") else 0.05, family=key == "C1")
        check(y, s, r)
        if key in ("M12", "C0"):
            name = "baseline:M12" if key == "M12" else "ensemble:E_C_mean"
            expected = old[name]
            np.testing.assert_allclose(s, ensemble.load(name, n), atol=1e-7)
            for k, v in expected["macro"].items():
                np.testing.assert_allclose(r["macro"][k], v, rtol=0, atol=1e-10)
            for unit, values in expected["units"].items():
                for k, v in values.items():
                    np.testing.assert_allclose(r["units"][unit][k], v, rtol=0, atol=1e-10)
        if key in ("C4", "C7"):
            original = raw if key == "C4" else fusion
            for i, u in enumerate(UNITS):
                shift = float(original[i, i, 0, 0] - s[i, i, 0, 0])
                unit = r["units"][u]
                unit["unshifted_cutoff"] = unit["threshold"] + shift
        if "C0" in results:
            r["paired_vs_C0"] = ev.paired(results["C0"], r)
        results[key] = r
        m = r["macro"]
        print(n, key, *[round(m[k], 5) for k in ("auc", "fpr", "fnr", "worst_recall")], flush=True)
    if n == 100:
        np.savez(
            CACHE / "plots.npz",
            y=y,
            **{k: np.stack([v[i, i] for i in range(6)]) for k, v in scores.items() if v.ndim == 4},
        )
    results["seconds"] = time.perf_counter() - start
    results["peak_bytes"] = (
        getattr(psutil.Process().memory_info(), "peak_wset", None) if psutil else None
    )
    return results


def main():
    data, y = dataset()
    vec = baseline.embeddings(data)
    results = {}
    CACHE.mkdir(parents=True, exist_ok=True)
    for n in (5, 30, 100):
        results[n] = run(data, y, vec, n)
        (OUT / "comparison.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
        (OUT / "progress.json").write_text(
            json.dumps(dict(stage="comparison", draws=n), indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
