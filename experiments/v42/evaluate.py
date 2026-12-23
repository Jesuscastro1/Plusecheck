"""One operating rule for every development score. No tuning on target labels."""

import numpy as np

from experiments.v41.cache import UNITS
from experiments.v41.study import cutoff

BUDGETS = (0.01, 0.02, 0.03, 0.04, 0.045, 0.05)
BOOT = np.random.default_rng(42).integers(0, 6, size=(2000, 6))


def ranking(y, s):
    """One ROC per draw. Integrate the linear interpolation across tied points."""
    values = []
    for row in s:
        order = np.argsort(-row, kind="stable")
        truth = y[order]
        last = np.r_[np.diff(row[order]) != 0, True]
        tp = np.r_[0, np.cumsum(truth)[last]]
        fp = np.r_[0, np.cumsum(1 - truth)[last]]
        t = tp / tp[-1]
        f = fp / fp[-1]
        ap = np.sum(np.diff(t) * tp[1:] / (tp[1:] + fp[1:]))
        metrics = {"auc": np.sum(np.diff(f) * (t[:-1] + t[1:]) / 2), "ap": ap}
        for a in (0.01, 0.03, 0.05, 0.1):
            j = np.searchsorted(f, a, side="right")
            metrics[f"recall_at_{round(a * 100)}"] = t[j - 1]
            if a in (0.05, 0.1):
                ft = np.r_[f[:j], a]
                tt = np.r_[t[:j], np.interp(a, f, t)]
                area = np.sum(np.diff(ft) * (tt[:-1] + tt[1:]) / 2)
                metrics[f"pauc{round(a * 100)}"] = 0.5 * (1 + (area - a * a / 2) / (a - a * a / 2))
                if a == 0.05:
                    metrics["area5"] = area
        values.append(metrics)
    return {k: float(np.mean([m[k] for m in values])) for k in values[0]} | {
        "auc_draw_sd": float(np.std([m["auc"] for m in values]))
    }


def validate(y, s):
    if y.shape != (6, 208) or s.ndim not in (3, 4) or s.shape[-3] != 6 or s.shape[-1] != 208:
        raise ValueError("Mismatched units or query shapes")
    if s.ndim == 4 and s.shape[0] != 6:
        raise ValueError("Missing outer fold")
    if not np.isfinite(s).all() or not np.isin(y, [0, 1]).all() or not (y.sum(1) == 100).all():
        raise ValueError("Invalid score or labels")


def threshold(y, s, i, budget, family=False):
    # 4D scores: model and all calibration predictions belong to outer split i.
    fold = s if s.ndim == 3 else s[i]
    others = [j for j in range(6) if j != i and (not family or i // 3 == j // 3)]
    train = np.concatenate([fold[j][:, y[j] == 0] for j in others])
    return cutoff(train, budget)


def decisions(y, s, t):
    pred = s >= t
    faults = pred[:, y == 1]
    healthy = pred[:, y == 0]
    tp = int(faults.sum())
    fp = int(healthy.sum())
    fn = faults.size - tp
    tn = healthy.size - fp
    return dict(
        fpr=fp / healthy.size,
        fnr=fn / faults.size,
        recall=tp / faults.size,
        specificity=tn / healthy.size,
        precision=tp / max(1, tp + fp),
        f1=2 * tp / (2 * tp + fp + fn),
        adjusted_fnr=fn / faults.size,
        confusion=[[tn, fp], [fn, tp]],
        threshold=float(t),
        recall_draw_sd=float(np.std(faults.mean(axis=1))),
    )


def avg(items, keys):
    return {k: float(np.mean([r[k] for r in items])) for k in keys}


def evaluate(y, s, budget=0.05, family=False, rank=None):
    validate(y, s)
    units = {}
    for i, u in enumerate(UNITS):
        rows = s[i] if s.ndim == 3 else s[i, i]
        t = threshold(y, s, i, budget, family)
        stats = ranking(y[i], rows) if rank is None else rank[u]
        units[u] = stats | decisions(y[i], rows, t)
    keys = [k for k in units[UNITS[0]] if k not in ("confusion", "threshold")]
    group = list(units.values())
    macro = avg(group, keys)
    macro.update(
        worst_auc=min(r["auc"] for r in group),
        worst_recall=min(r["recall"] for r in group),
        worst_fpr=max(r["fpr"] for r in group),
        worst_fnr=max(r["fnr"] for r in group),
        coverage=1.0,
        abstention=0.0,
        rejection=0.0,
        diagnostic_gap=macro["recall_at_5"] - macro["recall"],
    )
    return dict(macro=macro, units=units, fan=avg(group[:3], keys), pump=avg(group[3:], keys))


def paired(control, method):
    out = {}
    for key in ("auc", "fpr", "fnr", "pauc5", "ap"):
        v = np.array([method["units"][u][key] - control["units"][u][key] for u in UNITS])
        out[key] = dict(
            mean=float(v.mean()), ci95=np.quantile(v[BOOT].mean(1), [0.025, 0.975]).tolist()
        )
    return out


def order(m):
    return (
        m["fpr"] >= 0.05,
        m["adjusted_fnr"],
        -m["worst_recall"],
        m["worst_fpr"],
        -m["pauc5"],
        -m["worst_auc"],
        -m["auc"],
    )
