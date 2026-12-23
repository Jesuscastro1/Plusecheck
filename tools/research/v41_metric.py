"""CPU-only development probes with no evaluation-set training."""

import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from experiments.v4.development import FOLDS, load
from tools.research.v4_features import features
from tools.research.v4_models import SOURCE

CACHE = Path("ml/data/interim/beats_iter3_plus_as2m.npz")
UNITS = ("id_00", "id_02", "id_04")


def fit_metric(groups):
    # Healthy within-unit differences only. Isotropic shrinkage stops unstable weights.
    v = np.mean([np.var(x, axis=0, ddof=1) for x in groups], axis=0)
    return 1 / np.sqrt(0.5 * v + 0.5 * v.mean() + 1e-12)


def compare(q, bank, w):
    center = bank.mean(axis=0, keepdims=True)
    scale = np.median(abs(bank - np.median(bank, axis=0)), axis=0)
    scores = {m: cdist(q, center, m).ravel() for m in ["cosine", "euclidean", "cityblock"]}
    scores["knn1"] = cdist(q, bank, "cosine").min(axis=1)
    scores["source_metric"] = np.linalg.norm((q - center) * w, axis=1)
    scores["diagonal_mahalanobis"] = np.linalg.norm((q - center) * fit_metric([bank]), axis=1)
    scores["robust"] = np.mean(
        abs(q - np.median(bank, axis=0)) / (scale + np.median(scale) + 1e-8), axis=1
    )
    return scores


def safe_bank(rows, draw, queries):
    refs = [
        r for r in rows if r["role"] == "enroll" and int(r["draw"]) == draw and int(r["rank"]) < 5
    ]
    keys = [r["path"] for r in refs]
    if (
        len(set(keys)) != 5
        or len(keys) != 5
        or set(keys) & queries
        or any(r["label"] != "normal" for r in refs)
    ):
        raise ValueError("Enrollment overlap, label or count")
    return keys


def metrics(y, s):
    f, t, _ = roc_curve(y, s, drop_intermediate=False)
    return dict(
        auc=roc_auc_score(y, s),
        ap=average_precision_score(y, s),
        pauc=roc_auc_score(y, s, max_fpr=0.1),
        tpr05=t[f <= 0.05].max(),
    )


def main():
    start = time.perf_counter()
    with FOLDS.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["machine_type"] in ("fan", "pump")
            and r["target"] in UNITS
            and r["role"] in ("target_test", "enroll")
        ]
    with np.load(CACHE, allow_pickle=False) as a:
        vectors = dict(zip(a["paths"], a["emb"].astype(float), strict=True))
        assert len(vectors) == len(a["paths"])
    cnn = {}
    with SOURCE.open() as f:
        for r in csv.DictReader(f):
            if r["variant"] in ("V2", "V3.1") and r["method"] == "latent_cosine" and r["k"] == "5":
                bucket = cnn.setdefault((r["variant"], r["machine"], int(r["draw"])), {})
                assert r["path"] not in bucket
                bucket[r["path"]] = (int(r["label"]), float(r["score"]))
    groups = {
        (m, u): [r for r in rows if r["machine_type"] == m and r["target"] == u]
        for m in ("fan", "pump")
        for u in UNITS
    }
    query_paths = {r["path"] for r in rows if r["role"] == "target_test"}
    banks = {
        (m, u, d): safe_bank(g, d, query_paths) for (m, u), g in groups.items() for d in range(5)
    }
    output = []
    train = 0.0
    for (m, u), g in groups.items():
        test = {r["path"]: int(r["label"] == "abnormal") for r in g if r["role"] == "target_test"}
        assert len(test) == 208 and sum(test.values()) == 100
        q = np.stack([vectors[p] for p in test])
        y = list(test.values())
        enrolled = {p for d in range(5) for p in banks[m, u, d]}
        dsp = {p: features(load(p)) for p in sorted(enrolled | set(test))}

        def array(keys, k, lookup=dsp):
            return np.array([lookup[p][k] for p in keys])

        for d in range(5):
            ids = banks[m, u, d]
            t = time.perf_counter()
            w = fit_metric(
                [
                    np.stack([vectors[p] for p in banks[m, other, d]])
                    for other in UNITS
                    if other != u
                ]
            )
            train += time.perf_counter() - t
            scores = compare(q, np.stack([vectors[p] for p in ids]), w)
            for key in ("rms", "envelope", "welch"):
                scores[key] = np.mean(
                    abs(array(test, key) - np.median(array(ids, key), axis=0)), axis=1
                )
            # Dimensionless dB and cosine scales fixed without fitting query distributions.
            scores["fusion"] = scores["envelope"] / 10 + scores["knn1"] * 10
            if u == "id_04":
                for variant in ("V2", "V3.1"):
                    values = cnn[variant, m, d]
                    assert set(values) == set(test) and all(values[p][0] == test[p] for p in test)
                    a = np.array([values[p][1] for p in test])
                    scores[variant] = a
                    scores[variant + "_beats"] = a + scores["knn1"]
                    scores[variant + "_dsp"] = a + scores["envelope"] / 100
                    scores[variant + "_all"] = a + scores["fusion"] / 10
            output.append(
                dict(
                    machine=m, unit=u, draw=d, results={k: metrics(y, v) for k, v in scores.items()}
                )
            )
        print(m, u, flush=True)
    summary = {}
    for name in output[-1]["results"]:
        for scope in ("six", "04"):
            subset = [
                r["results"][name]
                for r in output
                if (scope == "six" or r["unit"] == "id_04") and name in r["results"]
            ]
            if len(subset) == (30 if scope == "six" else 10):
                summary.setdefault(scope, {})[name] = {
                    k: np.mean([v[k] for v in subset]) for k in subset[0]
                }
    record = dict(
        experiment_id=["V41-E008", "V41-E009", "V41-E010", "V41-E035"],
        agent=3,
        hypothesis="Source variance weighting improves healthy prototype distance.",
        baseline="nearest BEATs, RMS and envelope",
        configuration="CPU, 768-dimensional vectors",
        git_commit="12878d1",
        dataset_version="MIMII 6 dB attempt4",
        split="00/02/04 development",
        enrollment="five healthy references, five matched draws",
        seed="frozen manifest",
        training="source within-unit diagonal variance with 50% shrinkage",
        fit_s=train,
        scoring="per-unit per-draw macro averages",
        threshold="ROC descriptive only",
        metrics=summary,
        results=output,
        runtime_s=time.perf_counter() - start,
        memory_mb=None,
        failures="CNN coverage only 04. No untouched evaluation, encoder inference or fine-tuning.",
        recommendation="Validate fixed scorers independently.",
        reproduction="uv run python -m tools.research.v41_metric",
        artifacts=["experiments/v41/metric.json", "docs/v41/metric.md"],
    )
    Path(record["artifacts"][0]).write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    print({s: {k: round(v["auc"], 4) for k, v in group.items()} for s, group in summary.items()})


if __name__ == "__main__":
    main()
