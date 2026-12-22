"""Aggregate only complete observed event folds. Pair each run to its own MAD control."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

OUT = Path("experiments/phase-2.1")
ROOT = Path("ml/artifacts/corrections/runs")
REPORT = Path("docs/phases/phase-2.1-localization.md")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def key(r):
    return tuple(r[k] for k in ["machine", "unit", "path", "kind", "ms", "snr_db", "seed"])


def summarize(rows):
    by_group = defaultdict(list)
    counts = defaultdict(int)
    for r in rows:
        if r["kind"] in ("clean", "hum"):
            counts[r["kind"]] += int(r["fp"])
            counts["n" + r["kind"]] += 1
            continue
        level = r["level"]
        for kind in ["all", r["kind"]]:
            for duration in ["all", r["ms"]]:
                for band in ["all", level, "eligible" if r["snr"] >= 0 else "below"]:
                    by_group[kind, duration, band].append(r)
    result = []
    for (kind, duration, band), group in sorted(by_group.items()):
        hits = sum(int(r["tp"]) for r in group)
        mass = [
            float(r["frequency_mass"])
            for r in group
            if r.get("frequency_mass") != ""
            and r.get("frequency_mass") is not None
            and r["kind"] != "burst"
        ]
        fp = sum(int(r["fp"]) for r in group) + counts["clean"] + counts["hum"]
        overall = (kind, duration, band) == ("all", "all", "eligible")
        result.append(
            dict(
                kind=kind,
                ms=duration,
                band=band,
                n=len(group),
                tp=hits,
                old_tp=sum(int(r["old_tp"]) for r in group),
                recall=hits / len(group),
                mean_frequency_iou=mean(float(r["frequency_iou"]) for r in group),
                mean_time_iou=mean(float(r["iou"]) for r in group),
                narrow_mass=mean(mass)
                if len(mass) == sum(r["kind"] != "burst" for r in group) and mass
                else "",
                clean_fa_min=6 * counts["clean"] / counts["nclean"] if overall else "",
                f1=2 * hits / (hits + len(group) + fp) if overall else "",
            )
        )
    return result


def select(rows, ms="all"):
    return next(
        (r for r in rows if r["kind"] == "all" and r["ms"] == ms and r["band"] == "eligible"), {}
    )


def fmt(value):
    return f"{value:.3f}" if isinstance(value, (int, float)) else "-"


def compare(root=ROOT, output=OUT, report=REPORT):
    strata = {key(r): float(r["snr"]) for r in read(output / "event-diagnostics.csv")}
    assert len(strata) == 1296
    base = defaultdict(list)
    for r in read(output / "event-source192.csv"):
        if r["quantile"] == "99":
            base[(r["machine"], r["unit"])].append(r)
    assert len(base) == 6 and all(len(g) == 232 for g in base.values())
    runs = {"Source MAD": {(*k, "fixed"): v for k, v in base.items()}}
    for file in sorted(root.glob("*/events.csv")):
        name, m, token, unit, seed = file.parent.name.rsplit("_", 4)
        unit = token + "_" + unit
        rows = [r for r in read(file) if r["quantile"] == "99"]
        if len(rows) != 232 or {key(r) for r in rows} != {key(r) for r in base[m, unit]}:
            raise ValueError(f"Unpaired event records in {file}")
        runs.setdefault(name, {})[m, unit, seed] = rows
    for folds in runs.values():
        for rows in folds.values():
            for r in rows:
                if r["kind"] not in ("clean", "hum"):
                    v = strata[key(r)]
                    r.update(
                        snr=v,
                        level="<-10"
                        if v < -10
                        else "-10..<0"
                        if v < 0
                        else "0..<10"
                        if v < 10
                        else ">=10",
                    )
    lines = [
        "# Phase 2.1 localization by matched development fold",
        "",
        "Only completed p99 event files enter this snapshot. The CSV breaks recall down by",
        "event type, duration, in-band dB interval and their intersections. The analysis",
        "uses the same 64-bin in-band strata for every model. Rows below 0 dB stay",
        "separate from the main recall and F1. Aggregate counts repeat each background",
        "across fixtures and training seeds. They are not independent trials.",
        "",
        "| Model | Runs | Hits / eligible | Recall | MAD recall on same folds | "
        "64 ms recall | 256 ms | 1024 ms | "
        "Below floor | Clean FA/min | F1 | Band IoU | In-band mass |",
        "| --- |" + " ---: |" * 12,
    ]
    table = []
    for name, folds in runs.items():
        rows = summarize([r for g in folds.values() for r in g])
        control = select(summarize([r for m, u, _ in folds for r in base[m, u]]))
        main = select(rows)
        below = next(r for r in rows if (r["kind"], r["ms"], r["band"]) == ("all", "all", "below"))
        cols = [
            main["recall"],
            control["recall"],
            *[select(rows, ms).get("recall") for ms in ["64", "256", "1024"]],
            below["recall"],
            main["clean_fa_min"],
            main["f1"],
            main["mean_frequency_iou"],
            main["narrow_mass"],
        ]
        lines.append(
            f"| {name} | {len(folds)} | {main['tp']} / {main['n']} | "
            + " | ".join(map(fmt, cols))
            + " |"
        )
        table.extend(
            dict(model=name, machine="all", unit="all", training_seed="all", **r) for r in rows
        )
        for (m, u, s), group in folds.items():
            table.extend(
                dict(model=name, machine=m, unit=u, training_seed=s, **r)
                for r in summarize(group)
                if r["kind"] == "all" and r["band"] == "eligible"
            )
    lines += [
        "",
        "All matched thresholds use 192 validation normals after holding out",
        "24 proxy clips. The separate diagnostic sweep used all 216 normals.",
        "The fixed source MAD reference appears once per fold. Each model's adjacent",
        "control repeats that fold for every available seed. F1 includes spurious",
        "events on clean and hum controls. Band IoU uses the temporally closest",
        "prediction by maximum IoU, assigning zero when no interval overlaps.",
        "In-band mass is the fraction of squared heat inside annotated filter",
        "support over touching frames for tones and sweeps. Smaller fractions",
        "indicate more off-band energy. Different Mel grids affect support.",
        "",
    ]
    for other in ("V2", "DN3-32"):
        both = set(runs.get("DN1", {})) & set(runs.get(other, {}))
        if not both:
            lines.append(f"DN1 versus {other} has no matched event files yet.")
            continue
        a, b = [
            summarize([r for job in sorted(both) for r in runs[name][job]])
            for name in ("DN1", other)
        ]
        lines.append(f"DN1 minus {other} on {len(both)} paired runs")
        for duration, metric in [
            ("64", "recall"),
            ("all", "mean_frequency_iou"),
            ("all", "narrow_mass"),
        ]:
            left, right = select(a, duration).get(metric), select(b, duration).get(metric)
            if isinstance(left, float) and isinstance(right, float):
                lines.append(
                    f"- {duration} {'ms ' if duration != 'all' else ''}{metric.replace('_', ' ')}"
                    f" changed by {left - right:+.4f}."
                )
        lines.append("")
    lines += [
        "",
        "See [event corrections](phase-2.1-events.md) and the "
        "[strata CSV](../../experiments/phase-2.1/localization.csv).",
        "Regenerate with `uv run python tools/research/localization21.py` after each new batch.",
    ]
    with (output / "localization.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    report.write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    compare()
