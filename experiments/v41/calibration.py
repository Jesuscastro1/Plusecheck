"""Development only. Fit operating thresholds with a complete unit held out."""

import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score, roc_curve

from experiments.v41.cache import ROOT, UNITS
from tools.research.v41_metric import CACHE

TARGETS = (0.01, 0.025, 0.05, 0.10)


def fusion(raw, y):
    with np.load(CACHE, allow_pickle=False) as data:
        vectors = dict(zip(data["paths"], data["emb"].astype(float), strict=True))
    result = np.empty_like(raw, dtype=float)
    for i, u in enumerate(UNITS):
        with np.load(ROOT / (u.replace("/", "_") + ".npz"), allow_pickle=False) as b:
            assert np.array_equal(y[i], b["labels"])
            x = np.stack([vectors[p] for p in b["paths"]])
            for d, bank in enumerate(b["banks"]):
                idx = bank[:5]
                assert len(set(idx)) == 5 and min(idx) >= 208
                result[i, d] = raw[i, d] / 10 + 10 * cdist(x[:208], x[idx], "cosine").min(axis=1)
    return result


def thresholds(x, y, i):
    other = np.arange(len(x)) != i
    labels = np.broadcast_to(y[:, None, :], x.shape)
    healthy = x[other][labels[other] == 0]
    family = other & (np.arange(len(x)) // 3 == i // 3)
    same = x[family][labels[family] == 0]
    median = np.median(healthy)
    mad = np.median(abs(healthy - median))
    f, t, c = roc_curve(labels[other].ravel(), x[other].ravel(), drop_intermediate=False)
    return {
        **{f"global_{a}": np.quantile(healthy, 1 - a, method="higher") for a in TARGETS},
        "category": np.quantile(same, 0.95, method="higher"),
        "mad": median + 1.645 * 1.4826 * mad,
        "equal_cost": c[np.argmax(t - f)],
        **{f"recall_{a}": c[np.argmax(t >= a)] for a in (0.8, 0.9)},
    }


def confusion(y, alerts):
    counts = np.bincount((2 * y + alerts.astype(int)).ravel(), minlength=4)
    tn, fp, fn, tp = map(int, counts)
    return dict(
        tn=tn, fp=fp, fn=fn, tp=tp, fpr=fp / (fp + tn), miss=fn / (fn + tp), recall=tp / (tp + fn)
    )


def evaluate(x, y):
    if (
        x.shape != (6, 5, 208)
        or y.shape != (6, 208)
        or not np.isfinite(x).all()
        or not (np.all(np.isin(y, [0, 1])) and np.all(y.sum(axis=1) == 100))
    ):
        raise ValueError("Unmatched or invalid cohorts")
    cuts = [thresholds(x, y, i) for i in range(6)]
    labels = np.broadcast_to(y[:, None, :], x.shape)
    alerts = {k: x >= np.array([row[k] for row in cuts])[:, None, None] for k in cuts[0]}
    fixed = alerts["global_0.05"]
    rows = []
    curves = []
    for i, u in enumerate(UNITS):
        f, t, _ = roc_curve(labels[i].ravel(), x[i].ravel(), drop_intermediate=False)
        rows.append(
            dict(
                unit=u,
                thresholds=cuts[i],
                fixed=confusion(labels[i], fixed[i]),
                draws=[confusion(y[i], pred) for pred in fixed[i]],
                auc=np.mean([roc_auc_score(y[i], s) for s in x[i]]),
                quantiles=[
                    np.quantile(x[i][labels[i] == k], [0.05, 0.5, 0.95]).tolist() for k in (0, 1)
                ],
                descriptive_tpr=[float(t[f <= a].max()) for a in TARGETS],
                descriptive_fpr=[float(f[t >= a].min()) for a in (0.8, 0.9)],
            )
        )
        for c in np.quantile(x[i], np.linspace(0.01, 0.99, 21)):
            v = confusion(labels[i], x[i] >= c)
            curves.append([i, float(c), v["fpr"], v["recall"], v["tp"] / max(1, v["tp"] + v["fp"])])
    return dict(
        units=rows,
        auc=np.mean([r["auc"] for r in rows]),
        policies={k: confusion(labels, p) for k, p in alerts.items()},
        curve=curves,
    )


def history(values):
    # Standalone synthetic rule on normalized evidence, never chronological MIMII.
    prev = False
    avg = total = 0.0
    out = []
    for i, v in enumerate(values):
        avg = 0.4 * v + 0.6 * avg
        total = max(0, total + v - 0.8)
        current = v >= 1
        recent = values[max(0, i - 2) : i + 1]
        severe = v >= 2
        out.append(
            dict(
                immediate=current,
                repeat=severe or sum(x >= 1 for x in recent) >= 2,
                consecutive=severe or (prev and current),
                ewma=severe or avg >= 1,
                cusum=severe or total >= 1.5,
                median=severe or (len(recent) == 3 and bool(np.median(recent) >= 1)),
            )
        )
        prev = current
    return out


def main():
    start = time.perf_counter()
    with np.load(ROOT / "scores.npz", allow_pickle=False) as data:
        y = data["y"]
        scores = {k: data[k] for k in ["M0", "M1", "M12", "hierarchy", "personal"]}
    scores["fusion"] = fusion(scores["M0"], y)
    results = {name: evaluate(x, y) for name, x in scores.items()}
    for k, v in results.items():
        print(
            k,
            round(v["auc"], 5),
            [(round(p["fpr"], 4), round(p["miss"], 4)) for p in v["policies"].values()],
        )
    scenarios = {
        "transient": [0.4, 1.1, 0.5, 0.3],
        "severe": [0.2, 2.4, 0.1],
        "recurring": [1.1, 0.5, 1.15, 0.5],
        "persistent": [0.3, 1.2, 1.3, 1.4, 1.6, 1.7],
    }
    record = dict(
        experiment_id=["V41-E029", "V41-E030", "V41-E031", "V41-E032"],
        agent=8,
        hypothesis="Personal reference scaling improves 95th-percentile cutoff transfer.",
        baseline="M0 global_0.05",
        configuration="leave one unit out, all 5 draws matched",
        git_commit="12878d1",
        dataset_version="MIMII 6 dB attempt4",
        split="00/02/04 development",
        enrollment="five normal clips in each frozen draw",
        seed="deterministic",
        training="only other five units for each fold; category uses two other same-type units",
        scoring="equal draw and unit counts, threshold >=, no abstention",
        coverage=1,
        abstention=0,
        threshold="global_0.05 fixed comparison; other policies exploratory",
        metrics=results,
        runtime_s=time.perf_counter() - start,
        memory_mb=None,
        history={k: dict(scores=v, flags=history(v)) for k, v in scenarios.items()},
        failures="Repeated draws dependent. Simulated history. No target transfer guarantee.",
        recommendation="Keep thresholds exploratory; no model promotion.",
        reproduction="uv run python -m experiments.v41.calibration",
        artifacts=["experiments/v41/calibration.json", "docs/v41/calibration.md"],
    )
    Path(record["artifacts"][0]).write_text(
        json.dumps(record, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
