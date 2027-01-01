"""Generate development figures and numerical tables from paired results."""

import json
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import precision_recall_curve, roc_curve

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from pulsecheck_dsp import personal
from pulsecheck_dsp.localization import events

from experiments.v41.cache import UNITS
from experiments.v42.common import banks, dataset
from experiments.v42.ensemble import C, load, standardize

from .localization import FIELDS, challenge, match
from .replay import CACHE, OUT

DOC = Path("docs/v43")
METHODS = ["M12", "C0", "C4", "C7"]
ALL = json.loads((OUT / "comparison.json").read_text())
R = ALL["100"]
APP = json.loads((OUT / "conditions.json").read_text())


def table():
    rows = [
        "# Matched 100-draw development results",
        "",
        "C4 is the primary threshold experiment. Differences below compare C4 with C0.",
        "C7 adds relative spectral shape. All rates are fractions. Five enrollment clips per bank.",
        "",
        "| Metric | V4.1 M12 | V4.2 C0 | V4.3 C4 | Absolute | Relative | C7 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in R["C0"]["macro"]:
        a, b, c, d = [R[m]["macro"][k] for m in METHODS]
        rel = f"{(c - b) / b:+.2%}" if b else "n/a"
        rows.append(f"| {k} | {a:.5f} | {b:.5f} | {c:.5f} | {c - b:+.5f} | {rel} | {d:.5f} |")
    rows += [
        "",
        "## Per-unit results",
        "",
        "| Unit | Method | AUC | FPR | Miss | Precision | Recall | F1 | Oracle recall at 5% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for u in UNITS:
        for m in METHODS:
            r = R[m]["units"][u]
            rows.append(
                f"| {u} | {m} | "
                + " | ".join(
                    f"{r[k]:.4f}"
                    for k in ("auc", "fpr", "fnr", "precision", "recall", "f1", "recall_at_5")
                )
                + " |"
            )
    rows += [
        "",
        "## Paired changes vs C0",
        "",
        "| Method | Metric | Change | 95% interval |",
        "|---|---|---:|---|",
    ]
    for m in ("C4", "C7"):
        for k, v in R[m]["paired_vs_C0"].items():
            a, b = v["ci95"]
            rows.append(f"| {m} | {k} | {v['mean']:+.5f} | [{a:+.5f}, {b:+.5f}] |")
    rows += [
        "",
        "## Application only",
        "",
        "First bank, provisional enrollment. Rates are recordings with any marker, "
        "not predictions of failure.",
        "",
        "| Unit | Score AUC | Normal marker | Abnormal marker | Coverage |",
        "|---|---:|---:|---:|---:|",
    ]
    for u, r in APP.items():
        rows.append(
            f"| {u} | {r['auc']:.4f} | {r['normal_highlight']:.1%} | "
            f"{r['abnormal_highlight']:.1%} | {r['coverage']:.1%} |"
        )
    rows += [
        "",
        f"Macro application AUC {np.mean([r['auc'] for r in APP.values()]):.5f}.",
        "",
        "## Recording stress",
        "",
        "| Simulation | Median raw absolute dB | Gain dB | Shape dB | Warnings / 6 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in next(iter(APP.values()))["stress"]:
        group = [r["stress"][k] for r in APP.values()]
        rows.append(
            f"| {k} | "
            + " | ".join(
                f"{np.median([g[c] for g in group]):.3f}" for c in ("raw", "gain", "shape")
            )
            + f" | {sum(g['warning'] for g in group)} |"
        )
    (DOC / "tables.md").write_text("\n".join(rows) + "\n")


def fan(d, y, s, t):
    hits = (s >= t).mean(0)
    groups = {
        "Healthy": y == 0,
        "Usually missed": (y == 1) & (hits < 0.5),
        "Usually detected": (y == 1) & (hits >= 0.5),
    }
    levels = d["10_level"][:208]
    w = d["10_welch"][:208]
    centered = w - np.median(w, axis=1, keepdims=True)
    centers = np.median(d["10_welch"][banks(d, 100)], axis=(0, 1))
    shape = np.abs(centered - (centers - np.median(centers))).mean(1)
    env = d["10_envelope"][:208]
    rows = [
        "# Fan id_00 failure analysis",
        "",
        f"Source cutoff {t:.3f}. Groups use the fraction of banks firing "
        "on each query, split at half. Units are dB for level and "
        "median-centered Welch distance. Envelope peak is the strongest non-DC "
        "modulation bin in Hz. These are descriptive proxies only.",
        "",
        "| Group | Clips | Score p10 / median / p90 | Level | Shape distance | Envelope peak |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for name, g in groups.items():
        q = " / ".join(f"{v:.2f}" for v in np.percentile(s[:, g], [10, 50, 90]))
        rows.append(
            f"| {name} | {g.sum()} | {q} | {np.median(levels[g]):.2f} | "
            f"{np.median(shape[g]):.2f} | "
            f"{np.median(env[g].argmax(1) + 1) * 16000 / 4096:.2f} |"
        )
    order = s.mean(0).argsort()[::-1]
    highest = order[y[order] == 0][:5].tolist()
    recall = (s[:, y == 1] >= t).mean(1)
    rows += [
        "",
        f"Across banks recall spans {recall.min():.1%} to {recall.max():.1%}. "
        f"The five highest healthy mean scores belong to query indices {highest}.",
        "",
        "Mean standardized component scores in healthy, usually missed and usually detected groups",
        "",
    ]
    for name in C:
        z = standardize(dataset_labels, load(name, 100))[0, 0]
        rows.append(
            "- " + name + "  " + ", ".join(f"{z[:, g].mean():.3f}" for g in groups.values())
        )
    clusters = KMeans(n_clusters=3, random_state=43, n_init=10).fit_predict(d["10_state"][:208])
    rows += [
        "",
        "Three descriptive clusters of median band powers. "
        "These are not verified operating states.",
        "",
    ]
    for k in range(3):
        g = (clusters == k) & (y == 1)
        if g.any():
            rows.append(
                f"- Cluster {k} contains {g.sum()} abnormal recordings with "
                f"mean alert rate {hits[g].mean():.2%}."
            )
    rows += [
        "",
        "No target-specific correction. No independent confirmation. "
        "Review the overlap and transferred cutoff in the [plot](diagnostics.png).",
    ]
    (DOC / "fan-id-00-analysis.md").write_text("\n".join(rows) + "\n")


def plots(y, s, t):
    fig, axes = plt.subplots(3, 3, figsize=(14, 11), layout="constrained")
    a, b, c, d, e, f, g, h, j = axes.flat
    for k in ("C0", "C7"):
        score = arrays[k][0].mean(0)
        x, r, _ = roc_curve(y, score)
        p, q, _ = precision_recall_curve(y, score)
        a.plot(x, r, label=k)
        b.plot(q, p, label=k)
    a.set(title="Fan 00 · bank-mean ROC", xlabel="False alarm rate", ylabel="Recall")
    b.set(title="Fan 00 · bank-mean PR", xlabel="Recall", ylabel="Precision")
    for label, name in enumerate(("Healthy", "Abnormal")):
        c.hist(s[:, y == label].ravel(), bins=40, alpha=0.6, label=name, density=True)
    c.axvline(t, color="black", label="C0 cutoff")
    c.set(title="Fan 00 · C0 score density", xlabel="Score")
    for u in UNITS:
        r = R["C0"]["units"][u]
        d.scatter(r["threshold"], r["recall"], label=u)
    d.set(title="Transferred thresholds", xlabel="Cutoff", ylabel="Recall")
    for m in METHODS:
        r = R[m]
        e.scatter(r["macro"]["fpr"], r["macro"]["fnr"], label=m)
        f.plot(
            [u.replace("/id_", " ") for u in UNITS],
            [v["recall"] for v in r["units"].values()],
            "o-",
            label=m,
        )
    e.axvline(0.05, ls=":", color="gray")
    e.set(title="Operating points", xlabel="False alarm rate", ylabel="Miss rate")
    f.set(title="Per-unit recall", ylim=(0, 1))
    f.tick_params(axis="x", rotation=30)
    g.plot((s[:, y == 1] >= t).mean(1), label="C0")
    g.set(title="Fan 00 · enrollment sensitivity", xlabel="Bank", ylabel="Recall")
    gains = [-12, -6, -3, 3, 6, 12]
    for key in ("raw", "shape"):
        h.plot(
            gains,
            [np.median([r["stress"][f"{v:+}dB"][key] for r in APP.values()]) for v in gains],
            "o-",
            label=key,
        )
    h.set(title="Simulated gain", xlabel="Input dB", ylabel="Median difference dB")
    j.plot(np.sort((s[:, y == 1] >= t).mean(0)), label="Abnormal queries")
    j.set(title="Fan 00 · missed and detected", xlabel="Sorted query", ylabel="Fraction firing")
    for ax in axes.flat:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)
    fig.savefig(DOC / "diagnostics.png", dpi=120)


def examples():
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), layout="constrained")
    seen = set()
    for refs, x, meta in challenge("evaluation"):
        if meta["category"] not in ("simultaneous", "impulse") or meta["category"] in seen:
            continue
        db = np.concatenate([personal._db(r) for r in refs], 1)
        center = np.median(db, axis=1, keepdims=True)
        delta = personal._db(x) - center
        z = abs(delta) / np.maximum(2, 1.4826 * np.median(abs(db - center), axis=1, keepdims=True))
        pred = [tuple(e[k] for k in FIELDS) for e in events(z, delta)]
        truth = meta["truth"]
        if meta["category"] == "simultaneous" and len(match(pred, truth)) < 2:
            continue
        ax = axes[len(seen)]
        seen.add(meta["category"])
        freq = personal.mel_centers(personal.CFG)[1:-1]
        ax.pcolormesh(
            0.032 * (np.arange(z.shape[1]) + 1),
            freq,
            delta,
            cmap="coolwarm",
            vmin=-25,
            vmax=25,
            shading="nearest",
        )
        for boxes, color in ((truth, "black"), (pred, "yellow")):
            for a, b, low, h, _ in boxes:
                ax.add_patch(Rectangle((a, low), b - a, h - low, fill=False, color=color, lw=1.6))
        ax.set(
            title=f"{meta['category']} · black target / yellow detection",
            xlabel="Seconds",
            ylabel="Hz",
        )
        if len(seen) == 2:
            break
    if len(seen) != 2:
        raise ValueError("Missing illustrative case")
    fig.savefig(DOC / "examples.png", dpi=130)


if __name__ == "__main__":
    table()
    arrays = np.load(CACHE / "plots.npz")
    dataset_labels = arrays["y"]
    args = (dataset_labels[0], arrays["C0"][0], R["C0"]["units"][UNITS[0]]["threshold"])
    fan(dataset()[0][0], *args)
    plots(*args)
    examples()
