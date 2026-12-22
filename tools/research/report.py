"""Paired, stratified recording bootstrap and exploratory figures."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from screen import OUT, REG
from sklearn.metrics import roc_auc_score, roc_curve

DEST = Path("experiments/phase-2")


def write(name, rows):
    with (DEST / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def boot(y, s, seed):
    rng = np.random.default_rng(seed)
    pos = s[y == 1]
    neg = s[y == 0]
    a = rng.multinomial(len(pos), np.ones(len(pos)) / len(pos), size=2000)
    b = rng.multinomial(len(neg), np.ones(len(neg)) / len(neg), size=2000)
    delta = pos[:, None] - neg
    return ((a @ ((delta > 0) + 0.5 * (delta == 0))) * b).sum(1) / (len(pos) * len(neg))


def main():
    raw = []
    data = {}
    for path in sorted(OUT.glob("*/result.json")):
        run = json.loads((path.parent / "run.json").read_text())
        res = json.loads(path.read_text())
        with (path.parent / "scores.csv").open() as f:
            rows = sorted(csv.DictReader(f), key=lambda r: r["path"])
        y = np.array([int(r["label"]) for r in rows])
        info = {
            k: run[k] for k in ("variant", "machine", "target", "seed", "hash", "commit", "folds")
        }
        for method in ["mean", "top3", "max", "p95", "low", "middle", "high"]:
            s = np.array([float(r[method]) for r in rows])
            raw.append(
                dict(
                    **info,
                    method=method,
                    auc=roc_auc_score(y, s),
                    pauc=roc_auc_score(y, s, max_fpr=0.1),
                    normal=s[y == 0].mean(),
                    abnormal=s[y == 1].mean(),
                    zero_fraction=np.mean([float(r["zeros"]) for r in rows]),
                    validation=min(res["validation"]),
                    seconds=res["seconds"],
                    **res["profile"],
                )
            )
            if run["target"] == "id_04" and run["seed"] == 42 and method == "mean":
                data[run["variant"], run["machine"]] = (y, s, raw[-1], [r["path"] for r in rows])
    write("metrics.csv", raw)
    families = ["fan", "pump"]
    summary = []
    for key, (parent, features, arch) in REG.items():
        scores = []
        draws = []
        for i, m in enumerate(families):
            y, s, row, paths = data[key, m]
            yy, t, _, paired = data[parent or key, m]
            if paths != paired or not np.array_equal(y, yy):
                raise ValueError("Unpaired predictions")
            scores.append(row["auc"])
            draws.append(boot(y, s, 42 + i) - boot(y, t, 42 + i))
        diff = np.mean(draws, axis=0)
        lo, hi = np.quantile(diff, [0.025, 0.975])
        summary.append(
            dict(
                variant=key,
                parent=parent,
                mel=features.get("n_mels", 128),
                fft=features.get("n_fft", 1024),
                hop=features.get("hop", 512),
                channels=str(arch.get("channels", [32, 64, 128])),
                norm=arch.get("norm", "batch"),
                bottleneck=arch.get("bottleneck", 8),
                scoring="mean",
                fan=scores[0],
                pump=scores[1],
                macro=np.mean(scores),
                worst=min(scores),
                pauc=np.mean([data[key, m][2]["pauc"] for m in families]),
                delta=np.mean(
                    [data[key, m][2]["auc"] - data[parent or key, m][2]["auc"] for m in families]
                ),
                ci_low=lo,
                ci_high=hi,
                params=row["parameters"],
                bytes=row["weight_bytes"],
                macs=row["macs"],
                train_s=sum(data[key, m][2]["seconds"] for m in families),
            )
        )
    write("comparison.csv", summary)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for i, m in enumerate(families):
        for k, color in zip(["V2", "V3.1"], ["#106276", "#ca582b"], strict=True):
            y, s, r, _ = data[k, m]
            x, z, _ = roc_curve(y, s)
            for ax, limit in zip(axes[i, :2], [1, 0.1], strict=True):
                ax.plot(x, z, label=f"{k}  {r['auc']:.3f}", color=color)
                ax.set(
                    xlim=(0, limit), ylim=(0, 1), xlabel="False positive rate", ylabel=m + " TPR"
                )
                ax.plot([0, limit], [0, limit], ":", color="gray")
            for label_id, label in enumerate(["normal", "abnormal"]):
                axes[i, 2].hist(
                    s[y == label_id],
                    bins=18,
                    histtype="step",
                    color=color,
                    linestyle=["solid", "dashed"][label_id],
                    label=k + " " + label,
                )
        axes[i, 0].legend(title="Full AUC")
        axes[i, 2].set(xlabel="Patch mean MSE", ylabel="Recordings")
        axes[i, 2].legend(fontsize=8)
    for ax, title in zip(
        axes[0], ["ROC", "Low false positive region", "Score distributions"], strict=True
    ):
        ax.set_title(title)
    fig.suptitle("Exploratory id_04   /   seed 42   /   208 recordings per type")
    fig.savefig(DEST / "roc.png", dpi=140)
    fig, (ax, b) = plt.subplots(1, 2, figsize=(9, 7), layout="constrained")
    a = np.array([[r[k] for k in families] for r in summary])
    ax.imshow(a, vmin=0, vmax=1, cmap="RdBu", aspect="auto")
    for (i, j), v in np.ndenumerate(a):
        ax.text(
            j,
            i,
            f"{v:.3f}",
            ha="center",
            va="center",
            color="white" if abs(v - 0.5) > 0.27 else "black",
        )
    ax.set_xticks([0, 1], families)
    ax.set_yticks(range(len(REG)), list(REG))
    ax.set_title("Development AUC, id_04")
    for i, r in enumerate(summary):
        b.plot([r["ci_low"], r["ci_high"]], [i, i], color="#106276")
        b.scatter(r["delta"], i, color="#ca582b")
    b.set_yticks(range(len(REG)), [r["parent"] or "self" for r in summary])
    b.set_ylim(len(REG) - 0.5, -0.5)
    b.axvline(0, ls=":", color="grey")
    b.set_title("Macro change vs named control (95% CI)")
    fig.savefig(DEST / "effects.png", dpi=140)
    events = list(csv.DictReader((DEST / "events.csv").open()))
    results = []
    for model in ("Historical V2", "V2", "V3.1"):
        for prefix in ["fixed_", ""]:
            rows = [r for r in events if r["model"] == model and r["kind"] != "real"]

            def vals(k, rows=rows):
                return np.array([float(r[k]) for r in rows if r[k]])

            tp, fp, fn = [vals(prefix + k).sum() for k in ["tp", "fp", "fn"]]
            controls = [r for r in rows if r["kind"] in ("nuisance", "clean")]
            results.append(
                dict(
                    model=model,
                    rule=prefix or "source95",
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    precision=tp / max(1, tp + fp),
                    recall=tp / (tp + fn),
                    f1=2 * tp / (2 * tp + fp + fn),
                    iou=np.median(vals(prefix + "iou")),
                    freq=np.median(vals(prefix + "frequency_iou")),
                    onset=np.median(vals(prefix + "timestamp_error")),
                    alarms_min=vals(prefix + "fp", controls).sum() / 2,
                    median_gain_db=np.median(vals("gain_db")),
                    mass=np.median(vals("time_mass")),
                )
            )
    write("localization.csv", results)


if __name__ == "__main__":
    main()
