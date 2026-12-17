"""Attempt 4 protocol: frozen leave-one-unit-out folds and central scoring.

`folds` writes the fold file from the committed split manifest. `score` checks that a
method's score CSV covers exactly the expected target-test clips of every fold and mode,
then computes all metrics, so every method is scored identically.

Zero-shot (the gate mode): the reference set is the train/validation normals of the
other dev units; the target unit contributes only its test clips. Enrollment (secondary):
additionally K healthy clips from the target unit's *train* split, never from its tests.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from pulsecheck_ml.data.manifest import read_manifest
from sklearn.metrics import roc_auc_score, roc_curve

DEV_UNITS = ("id_00", "id_02", "id_04")
ENROLL_K = (5, 10, 50)
ENROLL_DRAWS = 5
FOLD_FIELDS = ["machine_type", "target", "role", "path", "label", "draw", "rank"]
TARGET_FPR = 0.1
BOOTSTRAP = 1000


def build_folds(manifest: Path, output: Path) -> None:
    rows = [r for r in read_manifest(manifest) if r.machine_id in DEV_UNITS]
    out: list[dict[str, Any]] = []
    for machine in sorted({r.machine_type for r in rows}):
        typed = [r for r in rows if r.machine_type == machine]
        units = sorted({r.machine_id for r in typed})
        if tuple(units) != DEV_UNITS:
            raise ValueError(f"{machine}: expected dev units {DEV_UNITS}, found {units}")
        for target in DEV_UNITS:
            for r in typed:
                base = {
                    "machine_type": machine,
                    "target": target,
                    "path": r.path,
                    "label": r.label,
                    "draw": "",
                    "rank": "",
                }
                if r.machine_id != target and r.split in ("train", "validation"):
                    if r.label != "normal":
                        raise ValueError(f"Non-normal reference clip: {r.path}")
                    out.append({**base, "role": f"reference_{r.split}"})
                elif r.machine_id == target and r.split == "test_seen":
                    out.append({**base, "role": "target_test"})
            pool = sorted(
                (r for r in typed if r.machine_id == target and r.split == "train"),
                key=lambda r: r.source_sha256,
            )
            for draw in range(ENROLL_DRAWS):
                picked = random.Random(f"{machine}/{target}/{draw}").sample(pool, max(ENROLL_K))
                for rank, r in enumerate(picked):
                    out.append(
                        {
                            "machine_type": machine,
                            "target": target,
                            "role": "enroll",
                            "path": r.path,
                            "label": r.label,
                            "draw": draw,
                            "rank": rank,
                        }
                    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FOLD_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)


def modes() -> list[str]:
    return ["zero_shot"] + [f"enroll_k{k}_d{d}" for k in ENROLL_K for d in range(ENROLL_DRAWS)]


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, fpr_max: float = TARGET_FPR) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(np.interp(fpr_max, fpr, tpr))


def metrics(labels: np.ndarray, scores: np.ndarray, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    boot = []
    for _ in range(BOOTSTRAP):  # stratified: keep class counts fixed
        idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        boot.append(roc_auc_score(labels[idx], scores[idx]))
    return {
        "n_normal": int(neg.size),
        "n_abnormal": int(pos.size),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "roc_auc_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "pauc_0_1_mcclish": float(roc_auc_score(labels, scores, max_fpr=TARGET_FPR)),
        "tpr_at_fpr_0_1": tpr_at_fpr(labels, scores),
    }


def score_file(folds: Path, scores: Path) -> dict[str, Any]:
    expected: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    with folds.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["role"] == "target_test":
                expected[(row["machine_type"], row["target"])][row["path"]] = row["label"]
    got: dict[tuple[str, str, str, str], dict[str, float]] = defaultdict(dict)
    with scores.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["variant"], row["machine_type"], row["target"], row["mode"])
            if row["path"] in got[key]:
                raise ValueError(f"Duplicate score: {key} {row['path']}")
            got[key][row["path"]] = float(row["score"])
    results: list[dict[str, Any]] = []
    for (variant, machine, target, mode), values in sorted(got.items()):
        want = expected.get((machine, target))
        if want is None or mode not in modes():
            raise ValueError(f"Unknown fold or mode: {machine} {target} {mode}")
        if set(values) != set(want):
            raise ValueError(f"{variant} {machine} {target} {mode}: test clips differ from folds")
        if not np.isfinite(list(values.values())).all():
            raise ValueError(f"Non-finite score in {variant} {machine} {target} {mode}")
        paths = sorted(want)
        labels = np.array([int(want[p] == "abnormal") for p in paths])
        results.append(
            {
                "variant": variant,
                "machine_type": machine,
                "target": target,
                "mode": mode,
                **metrics(labels, np.array([values[p] for p in paths])),
            }
        )
    return {
        "folds_sha256": hashlib.sha256(folds.read_bytes()).hexdigest(),
        "scores_sha256": hashlib.sha256(scores.read_bytes()).hexdigest(),
        "rows": results,
        "summary": summarize(results),
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean over the three dev folds; enrollment modes also averaged over draws per K."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        mode = row["mode"] if row["mode"] == "zero_shot" else row["mode"].rsplit("_d", 1)[0]
        groups[(row["variant"], row["machine_type"], mode)].append(row)
    out = []
    for (variant, machine, mode), group in sorted(groups.items()):
        targets = sorted({r["target"] for r in group})
        out.append(
            {
                "variant": variant,
                "machine_type": machine,
                "mode": mode,
                "complete": tuple(targets) == DEV_UNITS,
                "mean_roc_auc": float(np.mean([r["roc_auc"] for r in group])),
                "min_fold_roc_auc": float(
                    min(np.mean([r["roc_auc"] for r in group if r["target"] == t]) for t in targets)
                ),
                "mean_tpr_at_fpr_0_1": float(np.mean([r["tpr_at_fpr_0_1"] for r in group])),
                "mean_pauc_0_1_mcclish": float(np.mean([r["pauc_0_1_mcclish"] for r in group])),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("folds")
    f.add_argument("manifest", type=Path)
    f.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("folds", type=Path)
    s.add_argument("scores", type=Path)
    s.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "folds":
        build_folds(args.manifest, args.output)
    else:
        report = score_file(args.folds, args.scores)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for row in report["summary"]:
            print(json.dumps(row))


if __name__ == "__main__":
    main()
