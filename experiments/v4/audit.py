"""Independent development audit. No access to confirmation recordings."""

from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def audit_split(rows, target, personalized):
    """Require provenance for every window, rejecting cross-role reuse."""
    owners = {}
    roles = set()
    for r in rows:
        role = r["role"]
        if role not in {"train", "calibration", "enroll", "query"}:
            raise ValueError("unknown role")
        roles.add(role)
        if not r["machine"] or (r["machine"] == target) != (role in {"enroll", "query"}):
            raise ValueError("machine leakage")
        if role == "enroll" and r["label"] != 0:
            raise ValueError("unhealthy enrollment")
        for field in ("session", "source_sha256", "recording"):
            key = field, r[field]
            if not r[field] or owners.setdefault(key, role) != role:
                raise ValueError(f"missing or shared {field}")
    if "query" not in roles or ("enroll" in roles) != personalized:
        raise ValueError("incorrect evaluation mode")


def _groups(rows):
    groups = defaultdict(dict)
    labels = {}
    for r in rows:
        m, q, y = r["machine"], r["query"], r["label"]
        group = groups[m, r["draw"]]
        identity = m, y, r.get("rejected", False)
        if not q or not m or y not in (0, 1) or labels.setdefault(q, identity) != identity:
            raise ValueError("inconsistent query")
        if q in group:
            raise ValueError("duplicate query")
        group[q] = r
    if not groups:
        raise ValueError("empty evaluation")
    draws = {d for m, d in groups}
    for (m, _d), group in groups.items():
        if any(group.keys() != groups.get((m, other), {}).keys() for other in draws):
            raise ValueError("unmatched draws")
    return groups


def require_paired(left, right):
    def signature(rows):
        return {
            (m, d, q): (r["label"], r.get("rejected", False))
            for (m, d), group in _groups(rows).items()
            for q, r in group.items()
        }

    if signature(left) != signature(right):
        raise ValueError("unmatched queries")


def _metrics(group, threshold):
    kept = [r for r in group.values() if not r.get("rejected", False)]
    y = np.array([r["label"] for r in kept])
    scores = np.array([r["score"] for r in kept], dtype=float)
    if len(set(y)) != 2 or not np.isfinite(scores).all():
        raise ValueError("need finite scores and both classes")
    fp, tp, _ = roc_curve(y, scores, drop_intermediate=False)
    positive = scores >= threshold
    sensitivity = float(positive[y == 1].mean())
    return {
        "auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "pauc10": float(roc_auc_score(y, scores, max_fpr=0.1)),
        "fpr": float(positive[y == 0].mean()),
        "fnr": 1 - sensitivity,
        "sensitivity": sensitivity,
        "rejection": 1 - len(kept) / len(group),
        **{f"sensitivity_at_{p}pct": float(tp[fp <= p / 100].max()) for p in (1, 5, 10)},
    }


def summarize(rows, threshold):
    """Evaluate a supplied cutoff without optimizing it on evaluation queries."""
    if not np.isfinite(threshold):
        raise ValueError("invalid threshold")
    machines = defaultdict(list)
    for (machine, _), group in _groups(rows).items():
        machines[machine].append(_metrics(group, threshold))
    keys = list(next(iter(machines.values()))[0])
    per_machine = {
        name: {k: float(np.mean([r[k] for r in draws])) for k in keys}
        for name, draws in sorted(machines.items())
    }
    data = np.array([list(r.values()) for r in per_machine.values()])
    n = len(data)
    samples = np.random.default_rng(42).integers(n, size=(2000, n))
    intervals = np.percentile(data[samples].mean(axis=1), [2.5, 97.5], axis=0).T
    return {
        "exploratory": True,
        "threshold": float(threshold),
        "per_machine": per_machine,
        "macro": dict(zip(keys, data.mean(axis=0).tolist(), strict=True)),
        "worst_auc": float(data[:, 0].min()),
        "machine_ci95": dict(zip(keys, intervals.tolist(), strict=True)) if n > 1 else None,
        "draw_auc_range": {
            m: [min(values), max(values)]
            for m, draws in machines.items()
            if (values := [r["auc"] for r in draws])
        },
    }
