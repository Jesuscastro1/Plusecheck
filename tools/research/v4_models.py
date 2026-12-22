"""Recompute descriptive, threshold-free metrics for archived development scores."""

import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

SOURCE = Path("ml/artifacts/screen/enrollment_predictions.csv")
SUMMARY = Path("experiments/phase-2/enrollment.csv")
OUTPUT = Path("experiments/v4/models.json")


def key(row):
    return row["variant"], row["method"], row["machine"], int(row["draw"])


def metrics(rows):
    labels, scores = map(np.array, zip(*rows.values(), strict=True))
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return dict(
        auc=roc_auc_score(labels, scores),
        average_precision=average_precision_score(labels, scores),
        pauc10=roc_auc_score(labels, scores, max_fpr=0.1),
        **{f"sensitivity_at_{p}pct": tpr[fpr <= p / 100].max() for p in (1, 5, 10)},
    )


def main():
    start = time.perf_counter()
    groups = defaultdict(dict)
    with SUMMARY.open() as f:
        expected = {key(r): float(r["auc"]) for r in csv.DictReader(f) if r["k"] == "5"}
    with SOURCE.open() as f:
        for r in csv.DictReader(f):
            if r["k"] != "5":
                continue
            group = groups[key(r)]
            name = r["path"]
            label = int(r["label"])
            condition = "abnormal" if label else "normal"
            if name in group or not name.startswith(
                f"6_dB_{r['machine']}/{r['machine']}/id_04/{condition}/"
            ):
                raise ValueError("unexpected or duplicate query")
            group[name] = (label, float(r["score"]))
    if set(groups) != set(expected) or len(groups) != 240:
        raise ValueError("incomplete archive")
    paired = {}
    stats = defaultdict(list)
    for k, rows in groups.items():
        variant, method, machine, draw = k
        labels = {name: pair[0] for name, pair in rows.items()}
        if (
            len(rows) != 208
            or sum(labels.values()) != 100
            or labels != paired.setdefault(machine, labels)
        ):
            raise ValueError("unmatched queries")
        m = metrics(rows)
        if abs(m["auc"] - expected[k]) > 1e-9:
            raise ValueError("archived AUC mismatch")
        stats[variant, method, machine].append(m)
    results = []
    for variant, method in sorted({k[:2] for k in stats}):
        units = {}
        for machine in ("fan", "pump"):
            draws = stats[variant, method, machine]
            if len(draws) != 5:
                raise ValueError("missing draw")
            units[machine] = {k: round(float(np.mean([d[k] for d in draws])), 6) for k in draws[0]}
        results.append(
            dict(
                variant=variant,
                method=method,
                units=units,
                worst_auc=min(u["auc"] for u in units.values()),
                macro={
                    k: round(float(np.mean([u[k] for u in units.values()])), 6)
                    for k in units["fan"]
                },
            )
        )
    report = dict(
        experiment_id="v4-archive-id04",
        agent=4,
        hypothesis="Does spatial encoding improve on matched spectral distances?",
        git_commit="b7236529186af4969694fa58a2d613bc6977c717",
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        dataset="MIMII +6 dB",
        split="attempt4 development id_04 fan and pump",
        training="archived screen only",
        seed=42,
        enrollment="5 healthy x draws 0-4",
        preprocessing="source-standardized log Mel",
        architecture="V2 and V3.1 spatial AE",
        runtime_s=round(time.perf_counter() - start, 3),
        memory_bytes=None,
        metrics=list(results[0]["macro"]),
        results=results,
        limitations="Two inspected units. No frozen cutoff, session guarantees or new benchmarks.",
        recommendation="Keep statistical control. Do not promote from two units.",
        reproduce="python tools/research/v4_models.py",
    )
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
