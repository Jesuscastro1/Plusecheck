"""Exploratory paired development sweep. No shared query fitting."""

import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from pulsecheck_dsp import personal as p

from experiments.v4.audit import require_paired
from experiments.v4.development import FOLDS, ROOT, load, report

SIZES = [1, 3, 5, 10, 15]


def evaluate(fold, machine, seconds, all_rows, failures):
    length = seconds * p.CFG.sr
    tests = {r["path"]: int(r["label"] == "abnormal") for r in fold if r["role"] == "target_test"}
    banks = {}
    cache = {}
    profiles = {}
    for d in range(5):
        order = sorted(
            (int(r["rank"]), r["path"])
            for r in fold
            if r["role"] == "enroll" and int(r["draw"]) == d and r["label"] == "normal"
        )
        for size in SIZES:
            paths = [path for rank, path in order if rank < size]
            if len(set(paths)) != size or set(paths) & tests.keys() or len(tests) != 208:
                raise ValueError("invalid split")
            for q in paths:
                if q not in cache:
                    cache[q] = load(q)[:length]
                    profiles[q] = np.median(p._db(cache[q]), axis=1)
            ref = p.enroll({q: cache[q] for q in paths}, mode="benchmark")
            if "center_db" not in ref:
                failures[size][f"{machine}/{d}"] = ref["state"]
                continue
            center = np.asarray(ref["center_db"], np.float32)[:, None]
            scale = np.maximum(1.4826 * np.asarray(ref["mad_db"], np.float32)[:, None], p.FLOOR_DB)
            digest = {r["sha256"] for r in ref["reviews"].values()}
            prototype = np.median([profiles[path] for path in paths], axis=0)
            banks[size, d] = digest, center, scale, prototype
    print(machine, seconds, len(banks), "accepted", flush=True)
    for path, label in tests.items():
        x = load(path)[:length]
        rejected = not p.check_quality(x, p.CFG.sr, p.QUALITY).passed
        if not rejected:
            db = p._db(x)
            profile = np.median(db, axis=1)
        digest = p._hash(x)
        for (size, d), (hashes, center, scale, prototype) in banks.items():
            if digest in hashes:
                raise ValueError("query duplicates enrollment")
            score = distance = None
            if not rejected:
                z = (np.abs(db - center) / scale).ravel()
                k = int(np.ceil(z.size * 0.05))
                score = float(np.partition(z, -k)[-k:].mean())
                distance = float(np.mean(np.abs(profile - prototype)))
            all_rows[size].append(
                dict(
                    machine=machine,
                    draw=d,
                    query=path,
                    label=label,
                    score=score,
                    rejected=rejected,
                    distance=distance,
                )
            )


def compact(rows):
    stats = report(rows)
    return dict(
        macro=stats["macro"],
        auc_interval=stats["machine_ci95"]["auc"],
        worst=stats["worst_auc"],
        family_auc={f: v["auc"] for f, v in stats["family"].items()},
        unit_auc={m: v["auc"] for m, v in stats["per_machine"].items()},
        threshold=stats["threshold"],
        draw_ranges=stats["draw_auc_range"],
    )


def main():
    start = time.perf_counter()
    with FOLDS.open() as fp:
        folds = list(csv.DictReader(fp))
    cells = []
    for seconds in (5, 10):
        all_rows = {n: [] for n in SIZES}
        failures = {n: {} for n in SIZES}
        for family in ("fan", "pump"):
            for target in ("id_00", "id_02", "id_04"):
                subset = [r for r in folds if r["machine_type"] == family and r["target"] == target]
                evaluate(subset, f"{family}/{target}", seconds, all_rows, failures)
        for n, rows in all_rows.items():
            cell = dict(
                seconds=seconds,
                clips=n,
                failed_banks=failures[n],
                rejected_query_draws=sum(r["rejected"] for r in rows),
                attempted_query_draws=len(rows),
            )
            draws = [d for d in range(5) if sum(r["draw"] == d for r in rows) == 1248]
            cell["complete_draws"] = draws
            if draws:
                paired = [r for r in rows if r["draw"] in draws]
                alt = [dict(r, score=r["distance"]) for r in paired]
                require_paired(paired, alt)
                cell.update(personalized=compact(paired), median_l1=compact(alt))
            cells.append(cell)
    result = dict(
        experiment_id="v4-dev-002",
        agent="independent audit",
        hypothesis="Median clip profile L1 distance and larger banks may improve ranking.",
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sha256={
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                FOLDS,
                Path(__file__).resolve(),
                Path(p.__file__).resolve(),
                Path(__file__).with_name("audit.py").resolve(),
                Path(__file__).with_name("development.py").resolve(),
            ]
        },
        dataset="MIMII 6 dB",
        split="attempt4 dev 00/02/04 only",
        training="none",
        enrollment="Nested first 1/3/5/10/15 healthy clips, 5 draws, complete draws only",
        seed="frozen ranks; machine bootstrap 42",
        preprocessing="channel 0 16 kHz first 5 or 10 seconds, same query duration",
        architecture="mel-db-1 vs median clip profiles, median prototype and L1 dB",
        metrics="exploratory development per v4-validation",
        results=cells,
        limitations="See failed_banks per setting. Source clips end at ten seconds.",
        recommendation="No selection or confirmation based solely on this sweep",
        runtime_s=time.perf_counter() - start,
        memory_mb=None,
        reproduction="uv run python -m experiments.v4.sweep",
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
