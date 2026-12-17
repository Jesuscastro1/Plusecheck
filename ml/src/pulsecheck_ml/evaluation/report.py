"""Persist research results and score histograms without claiming production readiness."""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_report(output: Path, payload: dict[str, Any], scored: list[dict[str, Any]]) -> None:
    (output / "results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output / "scores.json").write_text(
        json.dumps(scored, indent=2, allow_nan=False), encoding="utf-8"
    )
    figure, axis = plt.subplots()
    for label in ("normal", "abnormal"):
        values = [row["score"] for row in scored if row["label"] == label]
        if values:
            axis.hist(values, bins=30, alpha=0.55, label=label)
    axis.set(
        xlabel="Mean patch reconstruction error", ylabel="Recordings", title="Research evaluation"
    )
    axis.legend()
    figure.savefig(output / "score-histogram.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    (output / "report.md").write_text(
        "# Research run\n\nSee results.json for metrics and scores.json for every recording.\n\n"
        "pAUC uses sklearn standardized partial AUC (max_fpr=0.1). PR uses average precision.\n\n"
        "This run alone does not pass a phase gate or establish diagnostic capability.\n",
        encoding="utf-8",
    )
