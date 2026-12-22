"""Cross-fit operating cutoffs while preserving target personalization."""

import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from pulsecheck_dsp import personal as p

from experiments.v4 import audit, sweep
from experiments.v4 import development as dev


def crossfit(rows):
    units = sorted({r["machine"] for r in rows})
    if len(units) != 6:
        raise ValueError("expected six distinct development units")
    per_unit = {}
    decisions = []
    for unit in units:
        source = [r for r in rows if r["machine"] != unit]
        target = [r for r in rows if r["machine"] == unit]
        if {r["query"] for r in target} & {r["query"] for r in source}:
            raise ValueError("shared calibration and test queries")
        t = dev.cutoff(source)
        calibration = audit.summarize(source, t)["macro"]
        if calibration["fpr"] > 0.05 + 1e-12:
            raise ValueError("invalid development calibration")
        per_unit[unit] = dict(
            threshold=t,
            calibration_fpr=calibration["fpr"],
            held_out=audit.summarize(target, t)["macro"],
        )
        decisions.extend(dict(r, score=r["score"] - t) for r in target)
    summary = audit.summarize(decisions, 0)
    return dict(
        units=per_unit,
        macro=summary["macro"],
        intervals=summary["machine_ci95"],
        above_fpr_limit=sum(v["held_out"]["fpr"] > 0.05 + 1e-12 for v in per_unit.values()),
    )


def main():
    start = time.perf_counter()
    with dev.FOLDS.open() as fp:
        folds = list(csv.DictReader(fp))
    sweep.SIZES = [5]
    paired = {5: []}
    failures = {5: {}}
    rms = {}
    for family in ("fan", "pump"):
        for target in ("id_00", "id_02", "id_04"):
            fold = [r for r in folds if r["machine_type"] == family and r["target"] == target]
            sweep.evaluate(fold, f"{family}/{target}", 10, paired, failures)
            for r in fold:
                if r["role"] == "target_test":
                    x = dev.load(r["path"])
                    rms[r["path"]] = float(np.sqrt(np.mean(x * x)))
    original = paired[5]
    if failures[5] or len(original) != 6240 or any(r["rejected"] for r in original):
        raise ValueError("eligibility changed from the primary run")
    methods = {
        "personalized": original,
        "median_l1": [dict(r, score=r["distance"]) for r in original],
        "rms_control": [dict(r, score=rms[r["query"]]) for r in original],
    }
    results = {}
    for name, rows in methods.items():
        audit.require_paired(original, rows)
        results[name] = crossfit(rows)
    files = [
        dev.FOLDS,
        Path(__file__).resolve(),
        *(Path(m.__file__).resolve() for m in [p, sweep, dev, audit]),
    ]
    result = dict(
        experiment_id="v4-dev-003",
        agent="independent audit",
        hypothesis="An alert cutoff calibrated on five machines transfers to the sixth.",
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sha256={
            str(path.relative_to(dev.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
        dataset="MIMII 6 dB",
        split="attempt4 dev 00/02/04 fan and pump, leave one unit out",
        training="calibrate macro FPR <=5% on other five units only",
        enrollment="5 x 10s healthy clips per draw, 5 draws; RMS ignores references",
        seed="frozen ranks; machine bootstrap 42",
        preprocessing="channel 0 16 kHz full ten seconds",
        architecture="mel-db-1, median profile L1 dB, unnormalized RMS",
        metrics="cross-fit operating points; intervals conditional on fitted thresholds",
        results=results,
        failures=failures[5],
        recommendation="Require independent machine and session calibration before deployment",
        runtime_s=time.perf_counter() - start,
        memory_mb=None,
        reproduction="uv run python -m experiments.v4.thresholds",
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
