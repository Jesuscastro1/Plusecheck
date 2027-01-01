"""Validate stored results and regenerate comparison, diagnostics and figures."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from experiments.v41.cache import UNITS
from experiments.v42.evaluate import BOOT, ranking

from .study import OUT, ROOT

DOC = Path("docs/v44")
KEYS = [
    "auc",
    "fpr",
    "fnr",
    "recall",
    "ap",
    "pauc5",
    "recall_at_1",
    "recall_at_3",
    "recall_at_5",
    "recall_at_10",
]


def read(path):
    return json.loads(path.read_text())


def reliability(y, p, n):
    bins = np.minimum((p * n).astype(int), n - 1)
    rows = []
    for j in np.unique(bins):
        idx = bins == j
        rows.append([int(idx.sum()), float(p[idx].mean()), float(y[idx].mean())])
    return rows, float(sum(a * abs(b - c) for a, b, c in rows) / p.size)


def quality(y, p):
    p = np.clip(p.astype(float), 1e-12, 1 - 1e-12)
    return dict(
        brier=np.mean((p - y) ** 2),
        nll=-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
        ece={k: reliability(y, p, k)[1] for k in (5, 10, 20)},
        bins=reliability(y, p, 10)[0],
    )


def delta(base, model):
    changes = {}
    for k in KEYS:
        d = np.array([model[u][k] - base[u][k] for u in UNITS])
        old = np.mean([base[u][k] for u in UNITS])
        changes[k] = dict(
            previous=old,
            new=old + d.mean(),
            absolute=d.mean(),
            relative=d.mean() / old if old else None,
            ci95=np.quantile(d[BOOT].mean(1), [0.025, 0.975]).tolist(),
        )
    return changes


def diagnostics(y, s, t):
    a, b = s[y == 0], s[y == 1]
    h = np.histogram_bin_edges(s, bins=15)
    overlap = np.minimum(np.histogram(a, h)[0] / len(a), np.histogram(b, h)[0] / len(b)).sum()
    f, r, _ = roc_curve(y, s)
    p, q, _ = precision_recall_curve(y, s)
    # Store bounded plotting samples only. Compute metrics on all scores.
    ri = np.linspace(0, len(f) - 1, min(121, len(f)), dtype=int)
    pi = np.linspace(0, len(p) - 1, min(121, len(p)), dtype=int)
    return dict(
        quantiles=[np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist() for v in (a, b)],
        threshold=t,
        overlap=overlap,
        roc=[f[ri].tolist(), r[ri].tolist()],
        pr=[q[pi].tolist(), p[pi].tolist()],
    )


def main():
    old = read(Path("experiments/v43/comparison.json"))["100"]
    banks = read(OUT / "banks.json")["100"]
    app = read(Path("experiments/v43/conditions.json"))
    events = read(OUT / "events.json")["evaluation"]["components"]
    fits = read(OUT / "fits.json")
    historic = np.load(".cache/v43/plots.npz")
    y = np.load(ROOT / "verified.npz")["y"]
    np.testing.assert_array_equal(y, historic["y"])
    methods = {k: old[k] for k in ["M12", "C0", "C4", "C7"]} | banks
    diagnostics_by_model = {}
    for k in ("C0", "C4", "C7"):
        diagnostics_by_model[k] = {}
        for i, u in enumerate(UNITS):
            s = historic[k][i]
            m = old[k]["units"][u]
            np.testing.assert_allclose(np.mean((s >= m["threshold"])[:, y[i] == 1]), m["recall"])
            diagnostics_by_model[k][u] = diagnostics(
                np.tile(y[i], len(s)), s.flatten(), m["threshold"]
            ) | dict(mean_query_sd=s.std(0).mean())
    for name, rows in fits.items():
        scores = np.load(ROOT / f"{name}.npz")["scores"].astype(float)
        diagnostics_by_model[name] = {}
        for i, u in enumerate(UNITS):
            r = rows[u]
            s, raw, platt = scores[i]
            r.update(ranking(y[i], s[None]))
            np.testing.assert_allclose(roc_auc_score(y[i], s), r["auc"])
            np.testing.assert_allclose((s[y[i] == 1] >= r["threshold"]).mean(), r["recall"])
            diagnostics_by_model[name][u] = diagnostics(y[i], s, r["threshold"]) | dict(
                raw=quality(y[i], raw), platt=quality(y[i], platt)
            )

        def avg(group, rows=rows):
            return {k: np.mean([rows[u][k] for u in group]) for k in KEYS}

        macro = avg(UNITS) | dict(
            worst_recall=min(r["recall"] for r in rows.values()),
            worst_fpr=max(r["fpr"] for r in rows.values()),
            coverage=1.0,
            abstention=0.0,
        )
        methods[name] = dict(
            macro=macro,
            fan=avg(UNITS[:3]),
            pump=avg(UNITS[3:]),
            pooled_auc=roc_auc_score(y.ravel(), scores[:, 0].ravel()),
            units={
                u: {k: r[k] for k in [*KEYS, "threshold", "confusion"]} for u, r in rows.items()
            },
            raw=quality(y, scores[:, 1]),
            platt=quality(y, scores[:, 2]),
        )
    lines = [
        "# Development comparison",
        "",
        "100 banks for DSP. One MIL fit per fold. Compare groups descriptively.",
        "",
        "Method | AUC | FPR | Miss | Recall | Worst recall | Worst FPR | Oracle recall at 5%",
        "---|---:|---:|---:|---:|---:|---:|---:",
    ]
    for name, m in methods.items():
        base = "mean-20-44" if name in fits else "five" if name in banks else "C0"
        m["control"] = base
        m["changes"] = delta(methods[base]["units"], m["units"])
        m["decision"] = "research only"
        lines.append(
            name
            + " | "
            + " | ".join(
                f"{m['macro'][k]:.4f}"
                for k in ["auc", "fpr", "fnr", "recall", "worst_recall", "worst_fpr", "recall_at_5"]
            )
        )
    lines.extend(
        [
            "",
            "## Synthetic localization",
            "",
            "Method | F1 | Click recall | Impulse recall | Controls highlighted (%)",
            "---|---:|---:|---:|---:",
        ]
    )
    for k, r in events.items():
        lines.append(
            k
            + " | "
            + " | ".join(
                f"{r[key]:.4f}" for key in ("f1", "clicks", "impulse", "controls_highlighted_pct")
            )
        )
    lines.extend(
        [
            "",
            "## Probability diagnostics",
            "",
            "Method | Raw Brier | Platt Brier | Raw NLL | Platt NLL | Raw ECE10 | Platt ECE10",
            "---|---:|---:|---:|---:|---:|---:",
        ]
    )
    for k in fits:
        m = methods[k]
        lines.append(
            k
            + " | "
            + " | ".join(
                f"{m[j][q] if q != 'ece' else m[j][q][10]:.4f}"
                for q in ("brier", "nll", "ece")
                for j in ("raw", "platt")
            )
        )
    result = dict(
        methods=methods,
        application={u: dict(auc=r.get("auc"), coverage=r["coverage"]) for u, r in app.items()},
        events=events,
        combined=None,
        reason="No independently supported fusion candidate",
    )
    (OUT / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (OUT / "diagnostics.json").write_text(json.dumps(diagnostics_by_model, allow_nan=False))
    (DOC / "tables.md").write_text("\n".join(lines) + "\n")
    plot(y, methods, historic, events)


def plot(y, methods, historic, events):
    fig, axes = plt.subplots(4, 3, figsize=(15, 14), layout="constrained")
    a = axes.flatten()
    name = "attention-20-44"
    fit = np.load(ROOT / f"{name}.npz")
    for i, u in enumerate(UNITS):
        s = fit["scores"][i, 0]
        r = methods[name]["units"][u]
        a[0].plot(*roc_curve(y[i], s)[:2], label=u)
        a[0].scatter(r["fpr"], r["recall"], s=14)
        p, q, _ = precision_recall_curve(y[i], s)
        a[1].plot(q, p)
        a[4].plot(
            (historic["C4"][i][:, y[i] == 1] >= methods["C4"]["units"][u]["threshold"]).mean(1),
            alpha=0.65,
        )
    a[0].legend(fontsize=7)
    for j in (0, 1):
        a[2].hist(fit["scores"][0, 0, y[0] == j], alpha=0.55, label=["Healthy", "Abnormal"][j])
    a[2].axvline(methods[name]["units"][UNITS[0]]["threshold"], color="black")
    a[2].legend()
    a[3].plot([0, 1], [0, 1], "k--")
    for k in ("raw", "platt"):
        a[3].plot(*np.array(methods[name][k]["bins"]).T[1:], "o-", label=k)
    a[3].legend()
    for k in ["C4", name]:
        a[5].plot(
            [u.replace("/id_", " ") for u in UNITS],
            [methods[k]["units"][u]["recall"] for u in UNITS],
            "o-",
            label=k,
        )
    a[5].tick_params(axis="x", rotation=30)
    a[5].legend()
    for ax, k in zip(a[6:9], ["frequency_iou", "clicks", "impulse"], strict=True):
        ax.bar(list(events), [r[k] for r in events.values()], color="#097778")
    for j, ax in enumerate(a[9:11]):
        found = False
        for i, u in enumerate(UNITS):
            pred = fit["scores"][i, 0] >= methods[name]["units"][u]["threshold"]
            ids = np.flatnonzero((y[i] == 1) & (pred == j))
            if len(ids):
                ax.plot(fit["times"].mean(1), fit["weights"][i, ids[0]])
                ax.set_xlabel(f"{u} query {ids[0]} / seconds")
                found = True
                break
        assert found
    a[11].scatter(methods["C4"]["macro"]["fpr"], methods["C4"]["macro"]["recall"], label="C4")
    for k in ("five", "medoids", name):
        m = methods[k]["macro"]
        a[11].scatter(m["fpr"], m["recall"], label=k)
    a[11].legend()
    for ax, title in zip(
        a,
        [
            "ROC and transferred points",
            "Precision vs recall",
            "Fan 00 logits and cutoff",
            "Observed vs predicted rate",
            "C4 recall by bank",
            "Recall by machine",
            "Matched frequency IoU",
            "Click recall",
            "Impulse recall",
            "Attention on a miss",
            "Attention on a detection",
            "Recall vs false alarm rate",
        ],
        strict=True,
    ):
        ax.set_title(title)
        ax.grid(alpha=0.15)
    fig.savefig(DOC / "diagnostics.png", dpi=125)


if __name__ == "__main__":
    main()
