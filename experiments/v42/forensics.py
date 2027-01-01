"""Historical paired five-draw replay. No threshold or detector selection."""

import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
from scipy.signal import spectrogram
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from experiments.v4.development import FOLDS, load
from experiments.v41.cache import ROOT, UNITS
from experiments.v41.calibration import fusion
from experiments.v41.study import cutoff, load_features, methods

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

OUT = Path(".cache/v42/forensics")
PRIMARY = ("M0", "M12", "fusion")


def verify(banks, history):
    if hashlib.sha256(FOLDS.read_bytes()).hexdigest() != history["manifest_sha256"]:
        raise ValueError("Historical fold hash mismatch")
    with FOLDS.open() as f:
        rows = list(csv.DictReader(f))
    for unit, b in zip(UNITS, banks, strict=True):
        fold = [r for r in rows if r["machine_type"] + "/" + r["target"] == unit]
        queries = {
            r["path"]: int(r["label"] == "abnormal") for r in fold if r["role"] == "target_test"
        }
        if (
            len(queries) != 208
            or len(set(b["paths"])) != len(b["paths"])
            or dict(zip(b["paths"][:208], b["labels"], strict=True)) != queries
            or len(b["banks"]) != 5
        ):
            raise ValueError("Query mismatch")
        for d, idx in enumerate(b["banks"]):
            refs = sorted(
                (int(r["rank"]), r["path"])
                for r in fold
                if r["role"] == "enroll" and r["label"] == "normal" and r["draw"] == str(d)
            )
            if (
                list(b["paths"][idx[:5]]) != [p for _, p in refs[:5]]
                or len(set(idx[:5])) != 5
                or min(idx[:5]) < 208
            ):
                raise ValueError("Reference mismatch")


def crossfit(x, y):
    cuts = []
    for i in range(len(y)):
        values = np.concatenate([x[j][:, y[j] == 0] for j in range(len(y)) if i != j])
        cuts.append(cutoff(values, 0.05))
    return np.asarray(cuts)


def diagnostic(y, x):
    """Retrospective ranking diagnostic only. Never alters operating predictions."""
    hits = np.zeros_like(x, dtype=bool)
    for d, raw in enumerate(x):
        negatives = np.sort(raw[y == 0])
        count = len(negatives) - np.searchsorted(negatives, raw, side="left")
        hits[d] = count <= 0.05 * len(negatives)
    return hits


def metrics(y, x, p):
    rows = []
    for draw in x:
        f, t, _ = roc_curve(y, draw, drop_intermediate=False)
        standardized = roc_auc_score(y, draw, max_fpr=0.05)
        rows.append(
            dict(
                auc=roc_auc_score(y, draw),
                average_precision=average_precision_score(y, draw),
                pauc05=standardized,
                raw05=0.00125 + (2 * standardized - 1) * (0.05 - 0.00125),
                pauc10=roc_auc_score(y, draw, max_fpr=0.1),
                **{f"recall_{k}": t[f <= k / 100].max() for k in (1, 3, 5, 10)},
            )
        )
    tn, fp, fn, tp = map(int, np.bincount((2 * y[None, :] + p.astype(int)).ravel(), minlength=4))
    return dict(
        **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        fpr=fp / (fp + tn),
        fnr=fn / (fn + tp),
        specificity=tn / (tn + fp),
        recall=tp / (tp + fn),
        precision=tp / max(1, tp + fp),
        f1=2 * tp / (2 * tp + fn + fp),
        min_draw_auc=float(min(r["auc"] for r in rows)),
        max_draw_auc=float(max(r["auc"] for r in rows)),
    )


def evidence(y, x, alerts):
    missed = (y[None, :] == 1) & ~alerts["M12"]
    overlap = diagnostic(y, x)
    rescue = alerts["M12"].any(axis=0)
    return dict(
        missed=int(missed.sum()),
        transfer_compatible=int((missed & overlap).sum()),
        ranking_overlap=int((missed & ~overlap).sum()),
        bank_sensitive=int((missed & rescue).sum()),
        unique_missed=int(missed.any(axis=0).sum()),
        always_missed=int(missed.all(axis=0).sum()),
        rescued_by={k: int((missed & p).sum()) for k, p in alerts.items() if k != "M12"},
        missed_by_all_primary=int((missed & ~alerts["M0"] & ~alerts["fusion"]).sum()),
    )


def replay(banks, y):
    with np.load(ROOT / "scores.npz", allow_pickle=False) as cache:
        if not np.array_equal(y, cache["y"]):
            raise ValueError("Historical labels changed")
        scores = {k: cache[k] for k in cache.files if k != "y"}
    short = []
    for i, b in enumerate(banks):
        prefix = {k.replace("2.5_", "10_"): v for k, v in b.items() if k.startswith("2.5_")}
        for d, idx in enumerate(b["banks"]):
            exact = methods(b, idx[:5])
            for k, v in exact.items():
                if not np.allclose(v, scores[k][i, d], rtol=0, atol=1e-10):
                    raise ValueError(f"Cache mismatch {k}")
            short.append(methods(prefix, idx[:5])["M12"])
    scores["fusion"] = fusion(scores["M0"], y)
    scores["short"] = np.stack(short).reshape(y.shape[0], 5, -1)
    return scores


def report():
    start = perf_counter()
    history = json.loads(Path("experiments/v41/validation.json").read_text())
    banks = load_features()
    verify(banks, history)
    y = np.stack([b["labels"].astype(int) for b in banks])
    scores = replay(banks, y)
    cuts = {k: crossfit(x, y) for k, x in scores.items()}
    alerts = {k: x >= cuts[k][:, None, None] for k, x in scores.items()}
    summary = {}
    for k, x in scores.items():
        units = {u: metrics(y[i], x[i], alerts[k][i]) for i, u in enumerate(UNITS)}
        for i, u in enumerate(UNITS):
            units[u]["threshold"] = float(cuts[k][i])

        def average(selected, unit_metrics=units):
            return {
                a: float(np.mean([unit_metrics[u][a] for u in selected]))
                for a in next(iter(unit_metrics.values()))
                if a not in ("threshold", "tn", "fp", "fn", "tp")
            }

        summary[k] = dict(
            units=units,
            macro=average(UNITS),
            family={m: average([u for u in UNITS if u.startswith(m)]) for m in ("fan", "pump")},
            worst_auc=min(v["auc"] for v in units.values()),
            worst_fnr=max(v["fnr"] for v in units.values()),
            worst_fpr=max(v["fpr"] for v in units.values()),
        )
    for k, archived in [
        ("M0", history["E001"]["results"]),
        ("M12", history["E037"]["results"]["candidate"]),
    ]:
        for u, old in archived["units"].items():
            for field in ("auc", "fpr", "fnr"):
                if abs(summary[k]["units"][u][field] - old["held_out"][field]) > 1e-9:
                    raise ValueError(f"Historical discrepancy {u} {k} {field}")
    OUT.mkdir(parents=True, exist_ok=True)
    cases = {}
    with (OUT / "predictions.jsonl").open("w", encoding="utf8") as stream:
        for i, (u, b) in enumerate(zip(UNITS, banks, strict=True)):
            predictions = {k: v[i] for k, v in alerts.items()}
            cases[u] = evidence(
                y[i],
                scores["M12"][i],
                {k: predictions[k] for k in (*PRIMARY, "M3", "M10", "short")},
            )
            for d, idx in enumerate(b["banks"]):
                refs = b["paths"][idx[:5]].tolist()
                for j, path in enumerate(b["paths"][:208]):
                    row = dict(
                        machine=u,
                        draw=d,
                        recording=str(path),
                        references=refs,
                        label=int(y[i, j]),
                        level_dbfs=float(b["10_level"][j]),
                        clipping=float(b["10_clipping"][j]),
                        state=None,
                        temporal_rms_cv=float(b["10_transient"][j, 0]),
                        rejected=False,
                        welch_nearest=float(2 * scores["M6"][i, d, j] - scores["M0"][i, d, j]),
                        beats_cosine=float(
                            (scores["fusion"][i, d, j] - scores["M0"][i, d, j] / 10) / 10
                        ),
                        branches={
                            k: dict(
                                score=float(v[i, d, j]),
                                threshold=float(cuts[k][i]),
                                margin=float(
                                    (v[i, d, j] - cuts[k][i]) / max(1e-9, abs(cuts[k][i]))
                                ),
                                prediction=int(predictions[k][d, j]),
                            )
                            for k, v in scores.items()
                        },
                    )
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            charts(u, b, y[i], {k: scores[k][i] for k in PRIMARY}, predictions, cuts["M12"][i])
    result = dict(
        experiment_id="V42-forensics",
        track="healthy-only personalized",
        agent=1,
        split_sha256=history["manifest_sha256"],
        training=None,
        seed="fixed historical draws",
        inputs="V41 score and feature cache + BEATs embeddings",
        coverage=1,
        rejection=0,
        abstention=0,
        enrollment="five healthy x five draws",
        runtime_s=perf_counter() - start,
        memory_bytes=None,
        model_size=None,
        latency="offline replay only",
        results=summary,
        evidence=cases,
        artifacts=OUT.as_posix(),
        reproduce="python -m experiments.v42.forensics",
    )
    Path("experiments/v42/forensics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(cases)


def charts(u, b, y, scores, p, cut):
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), layout="constrained")
    a = axes.flat
    x = scores["M12"]
    mask = np.broadcast_to(y, x.shape) == 1
    missed = mask & ~p["M12"]
    for keep, label in ((~mask, "normal"), (mask, "fault")):
        a[0].hist(x[keep], bins=28, alpha=0.6, label=label)
        a[3].scatter(np.broadcast_to(b["10_level"][:208], x.shape)[keep], x[keep], s=4, alpha=0.35)
    a[0].legend()
    a[0].axvline(cut, color="black")
    a[3].axhline(cut, color="black")
    for k, v in scores.items():
        for d, row in enumerate(v):
            f, t, _ = roc_curve(y, row)
            a[1].step(
                f,
                t,
                where="post",
                alpha=0.5,
                color={"M0": "C0", "M12": "C1", "fusion": "C2"}[k],
                label=k if d == 0 else None,
            )
    a[1].set_xlim(0, 0.1)
    a[1].legend()
    a[2].hist(x[missed], bins=20, color="C3")
    matrix = np.array([[(p[k] != p[later]).sum() for later in PRIMARY] for k in PRIMARY])
    a[4].imshow(matrix)
    a[4].set_xticks(range(3), PRIMARY)
    a[4].set_yticks(range(3), PRIMARY)
    for i, j in np.ndindex(matrix.shape):
        a[4].text(i, j, str(matrix[j, i]), ha="center", color="white", bbox={"facecolor": "black"})
    a[5].bar(range(5), missed.sum(axis=1))
    idx = np.where(missed.any(axis=0))[0]
    ids = [
        np.where(y == 0)[0][0],
        idx[0] if len(idx) else None,
        next(iter(np.where((mask & p["M12"]).any(axis=0))[0]), None),
    ]
    for ax, j in zip(axes[2], ids, strict=True):
        if j is not None:
            f, t, power = spectrogram(load(b["paths"][j]), fs=16000, nperseg=512)
            ax.imshow(
                10 * np.log10(power + 1e-12),
                origin="lower",
                aspect="auto",
                extent=(t[0], t[-1], f[0], f[-1]),
                vmin=-110,
                vmax=-30,
            )
            ax.set_xlabel(Path(b["paths"][j]).name + " | seconds")
    for ax, title in zip(
        a,
        [
            "Score distribution",
            "Recall vs false positives",
            "Missed fault scores",
            "Score vs dBFS",
            "Disagreement counts",
            "Misses per reference draw",
            "Healthy (Hz)",
            "Missed at least once (Hz)",
            "Detected at least once (Hz)",
        ],
        strict=True,
    ):
        ax.set_title(title)
    fig.suptitle(u + " | M12 diagnostics across five correlated draws")
    fig.savefig(OUT / (u.replace("/", "_") + ".png"))
    plt.close(fig)


if __name__ == "__main__":
    report()
