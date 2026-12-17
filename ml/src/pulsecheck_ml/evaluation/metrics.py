"""Explicitly grouped metrics with undefined groups reported, never silently omitted."""

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_metrics(labels: list[int], scores: list[float]) -> dict[str, Any]:
    if len(labels) != len(scores) or not labels or not np.isfinite(scores).all():
        raise ValueError("Metrics require equal nonempty finite labels/scores")
    if not set(labels) <= {0, 1}:
        raise ValueError("Labels must be binary")
    result: dict[str, Any] = {
        "count": len(labels),
        "normal": labels.count(0),
        "anomalous": labels.count(1),
    }
    if len(set(labels)) < 2:
        return {
            **result,
            "roc_auc": None,
            "pauc_0_1": None,
            "average_precision": None,
            "reason": "Only one class present",
        }
    return {
        **result,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pauc_0_1": float(roc_auc_score(labels, scores, max_fpr=0.1)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def grouped_metrics(scored: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for column in ("machine_type", "machine_id", "domain", "split"):
        result[column] = {}
        for value in sorted({str(row[column]) for row in scored}):
            rows = [row for row in scored if str(row[column]) == value]
            result[column][value] = binary_metrics(
                [int(row["label"] == "abnormal") for row in rows],
                [float(row["score"]) for row in rows],
            )
    return result
