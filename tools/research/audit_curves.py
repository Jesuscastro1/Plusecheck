"""Plot enrollment curves and observed draw ranges without pooling units."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from report import DEST


def main():
    with (DEST / "enrollment.csv").open() as f:
        rows = list(csv.DictReader(f))
    sizes = [0, 1, 3, 5, 10, 20]
    methods = {
        "latent_knn": ("Latent neighbors", "#6741a5"),
        "spectral_knn": ("Spectral neighbors", "#04796c"),
        "fusion": ("Fusion", "#b84a10"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for i, machine in enumerate(("fan", "pump")):
        for j, key in enumerate(("V2", "V3.1")):
            ax = axes[i, j]
            subset = [r for r in rows if r["variant"] == key and r["machine"] == machine]
            ax.axhline(0.5, ls=":", color="#88929e")
            ax.axhline(
                float(next(r["auc"] for r in subset if r["method"] == "mse")),
                color="#41444a",
                ls="--",
                label="Zero-shot MSE",
            )
            for method, (label, color) in methods.items():
                x = []
                means = []
                low = []
                high = []
                for idx, k in enumerate(sizes):
                    if k == 0 and method == "fusion":
                        continue
                    values = [
                        float(r["auc"])
                        for r in subset
                        if r["method"] == method and int(r["k"]) == k
                    ]
                    if len(values) != (5 if k else 1):
                        raise ValueError("Incomplete draws")
                    x.append(idx)
                    means.append(np.mean(values))
                    low.append(min(values))
                    high.append(max(values))
                ax.fill_between(x, low, high, color=color, alpha=0.12)
                ax.plot(x, means, color=color, marker="o", label=label)
            ax.set_title(f"{machine.title()} 04   /   {key}", loc="left", fontweight="bold")
            ax.set_xticks(range(len(sizes)), ["Source", "1", "3", "5", "10", "20"])
            ax.set_ylim(0, 1.03)
            ax.grid(axis="y", alpha=0.17)
            ax.spines[["right", "top"]].set_visible(False)
            if not j:
                ax.set_ylabel("Recording ROC-AUC")
    fig.suptitle(
        "Healthy references and detection on inspected units", fontsize=16, fontweight="bold"
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=4,
        frameon=False,
    )
    fig.text(
        0.5,
        0.025,
        "Bank size   /   Source uses 64 other-unit clips. "
        "Personal banks show means and ranges across five draws.",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(DEST / "audit-enrollment.png", dpi=145)


if __name__ == "__main__":
    main()
