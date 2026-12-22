"""Matched recording-level development comparisons. No data selection or training."""

import csv
import os
from collections import defaultdict
from itertools import product
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from matrix import location
from screen import OUT, REG, roles
from sklearn.metrics import roc_auc_score

DEST = Path("experiments/phase-2.1")
RUNS = Path("ml/artifacts/corrections/runs")
REPORT = Path("docs/phases/phase-2.1-comparison.md")
UNITS = list(product(("fan", "pump"), ("id_00", "id_02", "id_04")))
SEEDS = (42, 1337, 2026)
KEYS = (
    "V2 Cut64 Raw128 Hz50 FFT2048 Drop V2.1 V2.2 V3.0 V3.1 V3.2 C5 C6 V3.3 D1 "
    "DN1 DN2 DN3-11 DN3-32 DN4-4 DN4-16 DN4-32 DN5-8 DN5-16 DN5-32 DN6-layer DN6-none "
    "Slim P3 P4 P5 P6 V3.4 V3.5 D6 D7 B4"
).split()
FLOORS = ("rms", "mad_mean", "mad_top5", "mad_p95")
METHODS = ("mean", "top5", "p95")
CONTROLS = dict(
    zip(
        KEYS,
        (
            "mad_top5 V2 V2 Raw128 Raw128 Raw128 Cut64 V2.1 V2.2 V3.0 "
            "V3.1 V3.1 V3.1 V3.1 V3.1 V2 DN1 DN1 DN1 DN1 DN1 DN1 V2 V2 V2 DN1 DN1 "
            "V2 V3.1 V3.2 C5 C6 V3.1 V3.1 V3.1 V3.1 FFT2048"
        ).split(),
        strict=True,
    )
)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    file = DEST / (name + ".csv")
    with file.with_suffix(".tmp").open("w", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    file.with_suffix(".tmp").replace(file)


def weights(y, seed):
    rng = np.random.default_rng(seed)

    def sample(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=2000) / n

    return sample(int(y.sum())), sample(int(len(y) - y.sum()))


def ranks(y, s):
    if not np.isfinite(s).all():
        raise ValueError("Invalid score")
    diff = np.subtract.outer(s[y == 1], s[y == 0])
    return (diff > 0) + 0.5 * (diff == 0)


def bootstrap(table, draws):
    pos, neg = draws
    return ((pos @ table) * neg).sum(1)


def load():
    definitions = read(DEST / "floor.csv")
    data = defaultdict(dict)
    details = []
    for index, (m, t) in enumerate(UNITS):
        tests = roles(m, t)[2]
        y = np.array(list(tests.values()))
        draws = weights(y, 21000 + index)
        floor = [r for r in definitions if r["machine"] == m and r["unit"] == t]
        if [int(r["index"]) for r in floor] != list(range(len(y))) or [
            int(r["label"]) for r in floor
        ] != y.tolist():
            raise ValueError("Unexpected floor clip order")

        def add(stage, key, method, seed, rows, y=y, draws=draws, m=m, t=t):
            s = np.array([float(r[method]) for r in rows])
            table = ranks(y, s)
            auc = table.mean()
            pauc = roc_auc_score(y, s, max_fpr=0.1)
            samples = bootstrap(table, draws)
            item = (auc, pauc, samples)
            if stage == "floor":
                for j in SEEDS:
                    data[stage, key, method][m, t, j] = item
            else:
                data[stage, key, method][m, t, seed] = item
            details.append(
                dict(
                    stage=stage,
                    model=key,
                    score=method,
                    machine=m,
                    unit=t,
                    seed=seed,
                    auc=auc,
                    pauc=pauc,
                )
            )

        for method in FLOORS:
            add("floor", method, method, "", floor)
        for stage in ("screen", "legacy", "corrected"):
            for k, seed in product(KEYS if stage == "corrected" else REG, SEEDS):
                job = (k, m, t, seed)
                folder = (
                    location(job)
                    if stage == "legacy"
                    else (RUNS if stage == "corrected" else OUT) / "{}_{}_{}_{}".format(*job)
                )
                path = folder / "scores.csv"
                if not path.exists() or (
                    stage != "corrected" and not (folder / "result.json").exists()
                ):
                    continue
                rows = read(path)
                if len(rows) != len(tests) or {r["path"]: int(r["label"]) for r in rows} != tests:
                    raise ValueError(f"Unpaired recordings {path}")
                lookup = {r["path"]: r for r in rows}
                ordered = [lookup[p] for p in tests]
                for method in METHODS if stage == "corrected" else ("mean",):
                    add(stage, k, method, seed, ordered)
    write("comparison-cells", details)
    return data


def summarize(series, subset):
    units = defaultdict(list)
    for m, u, s in sorted(subset):
        units[m, u].append(series[m, u, s])
    means = [
        (
            k,
            np.mean([v[0] for v in values]),
            np.mean([v[1] for v in values]),
            np.mean([v[2] for v in values], axis=0),
        )
        for k, values in units.items()
    ]

    def family(m):
        values = [a for (f, _), a, _, _ in means if f == m]
        return np.mean(values) if values else ""

    metric = dict(
        macro=np.mean([v[1] for v in means]),
        fan=family("fan"),
        pump=family("pump"),
        worst=min(v[1] for v in means),
        pauc=np.mean([v[2] for v in means]),
    )
    return metric, np.mean([v[3] for v in means], axis=0)


def effect(a, b):
    delta = a[0]["macro"] - b[0]["macro"]
    lo, hi = np.quantile(a[1] - b[1], [0.025, 0.975])
    return dict(delta=delta, low=lo, high=hi)


def control(stage, k, method):
    if stage == "floor":
        return "floor", "mad_top5", "mad_top5"
    parent = CONTROLS[k] if stage == "corrected" else REG[k][0]
    if parent is None or parent in FLOORS:
        return "floor", "mad_top5", "mad_top5"
    return stage, parent, method


def rows(data):
    for stage in ("floor", "screen", "legacy", "corrected"):
        keys = FLOORS if stage == "floor" else KEYS if stage == "corrected" else REG
        for k in keys:
            methods = METHODS if stage == "corrected" else [k if stage == "floor" else "mean"]
            for method in methods:
                series = data.get((stage, k, method))
                if not series:
                    continue
                subset = set(series)
                stats = summarize(series, subset)
                ref = control(stage, k, method)
                floors = {name: summarize(data["floor", name, name], subset) for name in FLOORS}
                benchmark = max(floors, key=lambda z: floors[z][0]["macro"])
                paired = effect(stats, floors[benchmark])
                complete = len(subset) == 18
                if stage == "floor":
                    outcome = "baseline"
                elif not complete:
                    outcome = "insufficient evidence"
                elif paired["high"] < 0:
                    outcome = "performance regression"
                elif paired["low"] > 0:
                    outcome = "supported improvement"
                elif paired["delta"] > 0:
                    outcome = "promising but inconclusive"
                else:
                    outcome = "no measurable improvement"
                tag = "none"
                if stage in ("legacy", "screen"):
                    tag = "F11"
                    if k not in ("V2", "B3", "B4"):
                        tag += " F1"
                if stage == "corrected" and k in ("Raw128", "Hz50"):
                    tag = "F1"
                match = (
                    effect(stats, summarize(data[ref], subset))
                    if subset <= data.get(ref, {}).keys()
                    else dict(delta="", low="", high="")
                )
                yield dict(
                    stage=stage,
                    model=k,
                    method=method,
                    tag=tag,
                    units=len({key[:2] for key in subset}),
                    cells=6 if stage == "floor" else len(subset),
                    **stats[0],
                    control=ref[1],
                    **match,
                    **{name: v[0]["macro"] for name, v in floors.items()},
                    strongest=benchmark,
                    floor_delta=paired["delta"],
                    floor_low=paired["low"],
                    floor_high=paired["high"],
                    beats_all=paired["delta"] > 0,
                    outcome=outcome,
                )


def contrasts(data):
    for stage in ("screen", "legacy"):
        scores = data.get((stage, "V3.1", "mean"), {})
        control = data.get((stage, "V2", "mean"), {})
        subset = scores.keys() & control.keys()
        if len(subset) == 18:
            x, y = summarize(scores, subset), summarize(control, subset)
            yield dict(
                group=stage,
                model="V3.1",
                control="V2",
                method="mean",
                cells=18,
                auc=x[0]["macro"],
                reference=y[0]["macro"],
                **effect(x, y),
            )
    comparisons = [("F1", k, "Raw128") for k in ("Hz50", "V2.1", "FFT2048", "Drop")]
    comparisons += [("corrected", "V3.1", "V2")]
    comparisons += [("F12", k, CONTROLS[k]) for k in ("Cut64", "V2.1", "V2.2", "V3.0", "V3.1")]
    comparisons += [("spatial", k, "V3.1") for k in ("V3.2", "C5", "C6", "V3.3", "D1")]
    comparisons += [("dense", k, CONTROLS[k]) for k in KEYS if k.startswith("DN")]
    comparisons += [
        ("dense vs spatial", k, ref)
        for k in KEYS
        if k.startswith("DN")
        for ref in ("V2", "V3.1")
        if CONTROLS[k] != ref
    ]
    comparisons += [
        ("latent", k, ref)
        for k in ("DN4-4", "DN1", "DN4-16", "DN4-32")
        for ref in ("V3.1", "V3.2", "C5", "C6")
        if ref != "V3.1"
    ]
    comparisons += [("supplement", k, CONTROLS[k]) for k in KEYS[-10:]]
    comparisons += [
        ("matched count", k, ref)
        for k, ref in zip(
            ("DN4-16", "DN1", "DN4-32", "DN4-4"), ("P3", "P4", "P5", "P6"), strict=True
        )
    ]
    for group, k, ref in comparisons:
        for method in METHODS:
            scores = data.get(("corrected", k, method), {})
            control = data.get(("corrected", ref, method), {})
            subset = scores.keys() & control.keys()
            row = dict(
                group=group,
                model=k,
                control=ref,
                method=method,
                cells=len(subset),
                auc="",
                reference="",
                delta="",
                low="",
                high="",
            )
            if len(subset) == 18:
                x, y = summarize(scores, subset), summarize(control, subset)
                row.update(auc=x[0]["macro"], reference=y[0]["macro"], **effect(x, y))
            yield row


def f(number):
    return f"{number:.3f}" if number != "" else "—"


def interval(r, prefix=""):
    delta = r[prefix + "delta"]
    if delta == "":
        return "pending"
    return f"{delta:+.3f} [{f(r[prefix + 'low'])}, {f(r[prefix + 'high'])}]"


def report(summary, pairs):
    lines = [
        "# Phase 2.1 paired recording comparisons",
        "",
        "Generated with `python tools/research/compare21.py` from archived development scores. "
        "A dash indicates missing evidence. Pending comparisons require all 18 paired cells. "
        "See [all methods](../../experiments/phase-2.1/comparison.csv), "
        "[individual cells](../../experiments/phase-2.1/comparison-cells.csv) and "
        "[matched contrasts](../../experiments/phase-2.1/comparison-pairs.csv).",
        "",
        "## Consolidated ROC AUC",
        "",
        "The macro averages seeds within unit and then units equally. The worst score is "
        "the weakest unit mean. Partial rows are descriptive on available cells only. "
        "The floors column gives RMS, healthy MAD mean, MAD top 5% and MAD p95 on those same "
        "units in that order. The final classification compares against the highest of these "
        "four. The CSV includes its paired interval and whether the point estimate beats all "
        "four. No floor requires a training seed.",
        "",
        "F1 marks sparse support in two filters. F11 identifies the previous normal-loss "
        "selection protocol. These tags document exposure, without assigning causation. "
        "The historical screen and legacy full runs use padded-patch means. Corrected "
        "runs use synthetic selection and valid overlap-averaged maps. Their top5 denotes "
        "the highest 5% of map cells. The V2.1 cutoff is 20 Hz historically and 100 Hz "
        "in corrected runs.",
        "",
        "| Stage | Model | Score | Cells | Macro | Fan | Pump | Worst | pAUC | "
        "Control | Δ [95% CI] | Floors | Tag | vs strongest floor |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|",
    ]
    for r in summary:
        floor = " / ".join(f(r[n]) for n in FLOORS)
        lines.append(
            f"| {r['stage']} | {r['model']} | {r['method']} | {r['cells']} | "
            f"{f(r['macro'])} | {f(r['fan'])} | {f(r['pump'])} | {f(r['worst'])} | "
            f"{f(r['pauc'])} | {r['control']} | {interval(r)} | {floor} | "
            f"{r['tag']} | {r['outcome']} |"
        )
    lines.extend(
        [
            "",
            "## Paired contrasts",
            "",
            "All rows below use mean residuals. The matched contrasts CSV includes "
            "top 5% and p95 plus all DN4 against C3–C6 pairs. DN1 is also the 8-wide "
            "DN4 reference. C3 is V3.1 and C4 is V3.2. Channel counts do not equate "
            "latent sizes. Even C6 has 128 activations against at most 32 in DN4. "
            "DN1 and V2 differ in width, context and parameter count. DN5 preserves "
            "the V2 encoder. The filter comparison holds the 128-bin V2 architecture "
            "fixed. Cut64 isolates the cutoff before changing resolution.",
            "",
            "| Group | Model | Control | Paired cells | AUC | Control AUC | Δ [95% CI] |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in pairs:
        if row["method"] != "mean" or row["group"] in ("latent", "dense vs spatial"):
            continue
        lines.append(
            f"| {row['group']} | {row['model']} | {row['control']} | {row['cells']} "
            f"| {f(row['auc'])} | {f(row['reference'])} | {interval(row)} |"
        )
    lines.extend(["", "## Interpretation", ""])
    complete = [r for r in summary if r["stage"] == "corrected" and r["cells"] == 18]
    beat = [r["model"] + " " + r["method"] for r in complete if r["beats_all"]]
    if complete:
        lines.append(
            "Corrected point estimates above all four floors include " + ", ".join(beat) + "."
            if beat
            else "No completed corrected series exceeds all four model-free floors."
        )
    else:
        lines.append("Insufficient evidence for corrected models. No complete series yet.")
    for row in pairs:
        if (
            row["method"] != "mean"
            or row["cells"] != 18
            or row["group"] not in ("F1", "F12", "dense")
        ):
            continue
        verdict = (
            "Supported improvement"
            if row["low"] > 0
            else "Performance regression"
            if row["high"] < 0
            else "Promising but inconclusive"
            if row["delta"] > 0
            else "No measurable improvement"
        )
        lines.extend(
            [
                "",
                f"- {row['model']} against {row['control']} — {verdict.lower()} ({interval(row)}).",
            ]
        )
    lines.extend(
        [
            "",
            "## Statistical scope",
            "",
            "For each unit, draw 2,000 paired recording bootstraps separately within each "
            "label using seeds 21000–21005, ordered fan then pump and 00, 02, 04. Reuse the "
            "same recording counts across models and training seeds. AUC uses positive versus "
            "negative score comparisons with half credit for ties. Intervals are percentile "
            "intervals of paired differences. pAUC is standardized through FPR .10. "
            "All comparisons condition on these development units and fitted weights. "
            "Intervals are unadjusted for multiplicity. The strongest floor is identified "
            "descriptively on the same data. Treat findings as exploratory and retain all "
            "adverse results. Recording discrimination supplies no evidence of event timing.",
            "",
        ]
    )
    REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    data = load()
    summary = list(rows(data))
    pairs = list(contrasts(data))
    write("comparison", summary)
    write("comparison-pairs", pairs)
    report(summary, pairs)
    print(len(summary), "summaries", sum(r["cells"] == 18 for r in pairs), "complete contrasts")
