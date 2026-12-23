"""Agent 09 independent regression. Never loads confirmation data."""

import argparse
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from experiments.v4 import audit, controls, thresholds
from experiments.v4 import development as dev

UNITS = [f"{f}/id_0{i}" for f in ("fan", "pump") for i in (0, 2, 4)]
SPLIT = "38b6fcb89e6ffd0b7fbed242f358232bf954547829808e399fb50d8cd48060b1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(rows):
    result = {}
    for r in rows:
        m, q, d = r["machine"], r["query"], r["draw"]
        refs = r["refs"]
        if (
            m not in UNITS
            or type(d) is not int
            or d not in range(5)
            or not isinstance(q, str)
            or not q
            or len(refs) != 5
            or len(set(refs)) != 5
            or q in refs
            or type(r["label"]) is not int
            or r["label"] not in (0, 1)
            or type(r["rejected"]) is not bool
            or (not r["rejected"] and not np.isfinite(r["score"]))
        ):
            raise ValueError("invalid query or reference")
        key = m, d, q
        if key in result:
            raise ValueError("duplicate query")
        result[key] = (r["label"], tuple(sorted(refs)))
    return result


def evaluate(rows):
    canonical(rows)
    stats = thresholds.crossfit([dict(r, score=0.0) if r["rejected"] else r for r in rows])
    decisions = []
    for r in rows:
        if not r["rejected"]:
            t = stats["units"][r["machine"]]["threshold"]
            decisions.append(dict(r, score=r["score"] - t))
    stats["auc_draw_ranges"] = audit.summarize(decisions, 0)["draw_auc_range"]
    for m, unit in stats["units"].items():
        metrics = unit["held_out"]
        extra = []
        for d in range(5):
            batch = [r for r in rows if r["machine"] == m and r["draw"] == d]
            kept = [r for r in batch if not r["rejected"]]
            y = np.array([r["label"] for r in kept], bool)
            p = np.array([r["score"] >= unit["threshold"] for r in kept])
            tp = int((y & p).sum())
            extra.append(
                dict(
                    accuracy=float((p == y).mean()),
                    precision=tp / max(1, int(p.sum())),
                    f1=2 * tp / max(1, int(p.sum() + y.sum())),
                    coverage_adjusted_accuracy=float((p == y).sum() / len(batch)),
                )
            )
        metrics.update({k: float(np.mean([v[k] for v in extra])) for k in extra[0]})
        metrics.update(
            recall=metrics["sensitivity"],
            specificity=1 - metrics["fpr"],
            coverage=1 - metrics["rejection"],
        )
    by_unit = {m: stats["units"][m]["held_out"] for m in UNITS}
    keys = list(by_unit[UNITS[0]])
    data = np.array([[v[k] for k in keys] for v in by_unit.values()])
    indices = np.random.default_rng(42).integers(6, size=(2000, 6))
    ci = np.percentile(data[indices].mean(axis=1), [2.5, 97.5], axis=0).T
    stats.update(
        macro=dict(zip(keys, data.mean(axis=0).tolist(), strict=True)),
        intervals=dict(zip(keys, ci.tolist(), strict=True)),
        worst_auc=min(v["auc"] for v in by_unit.values()),
        family_auc={
            f: float(np.mean([v["auc"] for m, v in by_unit.items() if m.startswith(f)]))
            for f in ("fan", "pump")
        },
    )
    return stats


def compare(baseline, candidate):
    if canonical(baseline) != canonical(candidate):
        raise ValueError("changed references, labels or queries")
    rejected = {(r["machine"], r["draw"], r["query"]) for r in candidate if r["rejected"]}
    matched = [
        dict(r, rejected=(r["machine"], r["draw"], r["query"]) in rejected) for r in baseline
    ]
    audit.require_paired(matched, candidate)
    a, b = evaluate(matched), evaluate(candidate)
    delta = {}
    idx = np.random.default_rng(42).integers(6, size=(2000, 6))
    for k in b["macro"]:
        diff = np.array(
            [b["units"][m]["held_out"][k] - a["units"][m]["held_out"][k] for m in UNITS]
        )
        delta[k] = dict(
            mean=float(diff.mean()),
            ci95=np.percentile(diff[idx].mean(axis=1), [2.5, 97.5]).tolist(),
        )
    return dict(matched_baseline=a, candidate=b, paired_delta=delta)


def reproduce():
    if digest(dev.FOLDS) != SPLIT:
        raise ValueError("unexpected frozen manifest")
    with dev.FOLDS.open() as fp:
        folds = list(csv.DictReader(fp))
    rows = {name: [] for name in controls.METHODS}
    refs = {}
    for unit in UNITS:
        fold = [r for r in folds if r["machine_type"] + "/" + r["target"] == unit]
        controls.evaluate(fold, unit, rows)
        for d in range(5):
            refs[unit, d] = [
                r["path"]
                for r in fold
                if r["role"] == "enroll"
                and int(r["draw"]) == d
                and int(r["rank"]) < 5
                and r["label"] == "normal"
            ]
    return [
        dict(r, refs=refs[r["machine"], r["draw"]], nearest=w["score"])
        for r, w in zip(rows["envelope"], rows["welch_nearest"], strict=True)
    ]


def verify_m12(base, rows):
    from tools.research.v4_features import features

    spread = {}
    expected = {}
    for r in base:
        bank = tuple(r["refs"])
        if bank not in spread:
            e = np.array([features(dev.load(q))["envelope"] for q in bank], dtype=float)
            spread[bank] = np.median(abs(e - np.median(e, axis=0)).mean(axis=1))
        expected[r["machine"], r["draw"], r["query"]] = 0.5 * (
            r["score"] + r["nearest"] - spread[bank]
        )
    residual = max(abs(r["score"] - expected[r["machine"], r["draw"], r["query"]]) for r in rows)
    if residual > 1e-5:
        raise ValueError(f"M12 formula differs by {residual}")
    return float(residual)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path)
    arg = parser.parse_args()
    start = time.perf_counter()
    base = reproduce()
    result = evaluate(base)
    original = json.loads(Path(controls.__file__).with_suffix(".json").read_text())
    prior = original["results"]["envelope"]
    for m in UNITS:
        for k, v in prior["units"][m]["held_out"].items():
            np.testing.assert_allclose(result["units"][m]["held_out"][k], v, atol=1e-8, rtol=0)
    data = dict(
        agent="09",
        git_base=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        manifest_sha256=SPLIT,
        script_sha256=digest(Path(__file__)),
        protocol="docs/v41/validation.md",
        benchmark="MIMII 6dB, 6 dev units, 5 x 5 clean",
        seed=42,
        training="none",
        memory_mb=None,
        reproduction="uv run python -m experiments.v41.validation",
        E001=dict(
            hypothesis="V4 envelope reproducible",
            runtime_s=time.perf_counter() - start,
            results=result,
            assessment="Reproduced within development conditions",
        ),
        E037=dict(blocked="Awaiting frozen candidate"),
        E038=dict(blocked="Independent session and machine evidence missing. DCASE sealed."),
    )
    if arg.candidate:
        begin = time.perf_counter()
        rows = [
            json.loads(line) for line in arg.candidate.read_text(encoding="utf-8-sig").splitlines()
        ]
        data["E037"] = dict(
            hypothesis="Candidate improves on V4 envelope",
            candidate_sha256=digest(arg.candidate),
            max_score_error=verify_m12(base, rows),
            results=compare(base, rows),
            runtime_s=time.perf_counter() - begin,
            assessment="Development only",
        )
        data["reproduction"] += " --candidate .cache/v41/candidate.jsonl"
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
