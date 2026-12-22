"""Summarize stratified matches and threshold sweeps."""

import csv
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from event_audit import OUT, Q, save


def read(name):
    with (OUT / f"event-{name}.csv").open() as f:
        return list(csv.DictReader(f))


def key(r):
    return tuple(r[k] for k in ("path", "kind", "ms", "snr_db"))


if __name__ == "__main__":
    data = read("diagnostics")
    snr = {key(r): float(r["snr"]) for r in data}
    checks = [r for r in data if r["inside_peak"]]
    print(
        "loader",
        len(checks),
        min(float(r["inside_peak"]) for r in checks),
        max(float(r["outside_time_peak"]) for r in checks),
    )
    print("floor", sum(x < 0 for x in snr.values()), "tail", sum(int(r["tail"]) for r in data))
    oracle = []
    for kind, ms in product(["burst", "tone", "sweep"], ["64", "256", "1024"]):
        vals = [float(r["oracle_iou"]) for r in data if r["kind"] == kind and r["ms"] == ms]
        oracle.append(
            dict(kind=kind, ms=ms, n=len(vals), mean=np.mean(vals), low=min(vals), high=max(vals))
        )
    save("event-oracle", oracle)
    rows = read("sweep") + read("source")
    summary = []
    bins = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for method, label in [
        ("shape", "Personal FFT"),
        ("MAD", "Personal Mel"),
        ("source", "Source Mel"),
    ]:
        curve = []
        for q in [*Q, "legacy"]:
            group = [r for r in rows if r.get("method", "source") == method and r["quantile"] == q]
            if not group:
                continue
            pos = [r for r in group if key(r) in snr]
            above = [r for r in pos if snr[key(r)] >= 0]
            below = [r for r in pos if snr[key(r)] < 0]
            clean = [r for r in group if r["kind"] == "clean"]
            assert len(pos) == 1296 and len(clean) == 48
            fa = sum(int(r["fp"]) for r in clean) / 8
            tp = sum(int(r["tp"]) for r in above)
            fp = sum(int(r["fp"]) for r in group if key(r) not in snr or snr[key(r)] >= 0)
            f1 = 2 * tp / (len(above) + tp + fp)
            result = dict(
                method=method,
                q=q,
                legacy_tp=sum(int(r["old_tp"]) for r in pos),
                tp_all=sum(int(r["tp"]) for r in pos),
                n_above=len(above),
                tp_above=tp,
                n_below=len(below),
                tp_below=sum(int(r["tp"]) for r in below),
                recall=tp / len(above),
                clean_fa_min=fa,
                fp_above_and_controls=fp,
                f1=f1,
            )
            summary.append(result)
            if q == "legacy":
                print(result)
                continue
            curve.append((fa, tp / len(above)))
            if q != "99":
                continue
            print(result)
            axes[1].scatter(fa, tp / len(above), color="black", marker="x", s=70, zorder=4)
            points = []
            for lo in range(-40, 65, 5):
                subset = [r for r in pos if lo <= snr[key(r)] < lo + 5]
                if subset:
                    hits = sum(int(r["tp"]) for r in subset)
                    bins.append(dict(method=method, low=lo, n=len(subset), tp=hits))
                    points.append((lo + 2.5, hits / len(subset)))
            assert sum(r["n"] for r in bins if r["method"] == method) == 1296
            axes[0].plot(*zip(*points, strict=True), marker="o", label=label)
        axes[1].plot(*zip(*curve, strict=True), marker="o", label=label)
    save("event-summary", summary)
    save("event-bins", bins)
    axes[0].axvline(0, color="grey", ls="--")
    axes[0].set(
        title="Event matches by in-band power ratio",
        xlabel="Event / background (dB, 5 dB bins)",
        ylabel="Matched fraction at healthy p99",
    )
    axes[1].set(
        title="Healthy threshold sweep (× at p99)",
        xlabel="False alarms / clean minute",
        ylabel="Recall at or above 0 dB",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(OUT / "event-audit.png", dpi=150)
