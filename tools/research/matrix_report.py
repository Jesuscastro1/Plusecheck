"""Paired development matrix summaries. Only aggregate fully matched 18-run sets."""

import csv
import json
from pathlib import Path

import numpy as np
from matrix import BASE, jobs, location
from report import boot
from screen import REG, roles
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def record(job):
    model, machine, target, seed = job
    folder = location(job)
    run = json.loads((folder / "run.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    if (run["variant"], run["machine"], run.get("target", "id_04"), run["seed"]) != job:
        raise ValueError("Run identity mismatch")
    if run["hash"] != result["hash"]:
        raise ValueError("Run configuration mismatch")
    with (folder / "scores.csv").open() as f:
        raw = sorted(csv.DictReader(f), key=lambda r: r["path"])
    if len(raw) != 208 or {r["path"]: int(r["label"]) for r in raw} != roles(machine, target)[2]:
        raise ValueError("Unpaired test population")
    y = np.array([int(r["label"]) for r in raw])
    s = np.array([float(r["mean"]) for r in raw])
    auc = roc_auc_score(y, s)
    np.testing.assert_allclose(auc, result["auc"])
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    draw = boot(y, s, 100 * int(target[-1]) + int(machine == "pump"))
    low, high = np.quantile(draw, [0.025, 0.975])
    row = dict(
        **result,
        target=target,
        seed=seed,
        ap=average_precision_score(y, s),
        low=low,
        high=high,
        recall_at_1=tpr[fpr <= 0.01].max(),
        recall_at_10=tpr[fpr <= 0.1].max(),
    )
    return row, draw


def write(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(data):
    result = []
    for key, (parent, _, _) in REG.items():
        selected = [job for job in jobs() if job[0] == key]
        matched = [(parent or key, *job[1:]) for job in selected]
        if not all(item in data for item in selected + matched):
            continue
        scores = np.array([data[j][0]["auc"] for j in selected]).reshape(3, 3, 2)
        delta = np.mean(
            [data[j][0]["auc"] - data[c][0]["auc"] for j, c in zip(selected, matched, strict=True)]
        )
        low, high = np.quantile(
            np.mean(
                [data[j][1] - data[c][1] for j, c in zip(selected, matched, strict=True)], axis=0
            ),
            [0.025, 0.975],
        )
        result.append(
            dict(
                model=key,
                control=parent or key,
                macro=scores.mean(),
                fan=scores[:, :, 0].mean(),
                pump=scores[:, :, 1].mean(),
                worst_unit=scores.mean(axis=1).min(),
                worst_run=scores.min(),
                macro_seed_sd=scores.mean(axis=(0, 2)).std(ddof=1),
                pauc=np.mean([data[j][0]["pauc"] for j in selected]),
                delta=delta,
                low=low,
                high=high,
            )
        )
    return result


def final_report(data, summary):
    """Write only after all folds and seeds are present, including adverse runs."""
    reference = [j for j in jobs() if j[0] == "V2"]
    candidate = [("V3.1", *j[1:]) for j in reference]
    paired = list(zip(candidate, reference, strict=True))
    effect = np.mean([data[a][0]["auc"] - data[b][0]["auc"] for a, b in paired])
    low, high = np.quantile(
        np.mean([data[a][1] - data[b][1] for a, b in paired], axis=0), [0.025, 0.975]
    )
    seconds = sum(row["seconds"] for row, _ in data.values())
    lines = [
        "# Completed full-budget development matrix",
        "",
        f"All {len(data)} fits finished. Recorded training loop time totals "
        f"{seconds / 3600:.2f} hours, including four reused fits. This excludes preprocessing, "
        "evaluation, interruptions and other work.",
        "",
        f"V3.1 minus V2 macro AUC is {effect:+.4f} with a conditional 95% recording "
        f"bootstrap interval [{low:+.4f}, {high:+.4f}]. All units were previously inspected. "
        "See the [protocol and limitations](phase-2-extension.md).",
        "",
        "| Model | Fan | Pump | Macro | Seed SD | Worst unit | Worst run | pAUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            "| {model} | {fan:.3f} | {pump:.3f} | {macro:.3f} | "
            "{macro_seed_sd:.3f} | {worst_unit:.3f} | {worst_run:.3f} | "
            "{pauc:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "Worst unit averages the three seeds before taking the minimum. Worst run includes "
            "all seed variation. Results are exploratory and confer no gate decision.",
            "",
            "[Matched deltas](../../experiments/phase-2/matrix-summary.csv) and "
            "[per-run results](../../experiments/phase-2/matrix-recordings.csv).",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    data = {j: record(j) for j in jobs() if (location(j) / "result.json").is_file()}
    summary = summarize(data)
    write(BASE / "recording-metrics.csv", [r for r, _ in data.values()])
    write(BASE / "summary.csv", summary)
    print(f"{len(data)} of {len(list(jobs()))} runs, {len(summary)} complete comparisons")
    if len(data) == len(list(jobs())):
        dest = Path("experiments/phase-2")
        write(dest / "matrix-recordings.csv", [r for r, _ in data.values()])
        write(dest / "matrix-summary.csv", summary)
        Path("docs/phases/phase-2-matrix-results.md").write_text(
            final_report(data, summary), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
