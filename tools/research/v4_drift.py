"""Controlled monitoring experiment on simulated band levels, no machine data."""

import hashlib
import json
import random
import time
from pathlib import Path
from statistics import median

from app import history


def simulate(policy):
    rng = random.Random(42)
    original = median(rng.uniform(-0.1, 0.1) for _ in range(5))
    reference = original
    rows, flags, readings = [], [], {}
    for i in range(1, 46):
        # Independent healthy re-enrollment after repair changes normal level by +2 dB.
        if i == 36 and policy == "verified":
            reference = median(2 + random.Random(seed).uniform(-0.1, 0.1) for seed in range(5))
        increment = 0 if i <= 10 else (i - 10) * 0.4 if i <= 35 else 2
        level = increment + rng.uniform(-0.1, 0.1)
        error = abs(level - reference)
        events = [{"low_hz": 900, "high_hz": 1100}] if error >= 3 else []
        if i == 7:
            events.append({"low_hz": 2500, "high_hz": 2700})
        rows.append(dict(original_score=abs(level - original), events=events))
        if error >= 3:
            flags.append(i)
        if i in (7, 8, 25, 35, 36, 45):
            summary = history.trend(rows)
            readings[i] = dict(
                reference_db=reference,
                deviation_db=error,
                state=summary["state"],
                rolling_median=summary["rolling_median"][-1],
                ewma=summary["ewma"],
                slope=summary["slope_per_scan"],
                possible_change=summary["possible_change_scan"],
            )
        if policy == "adaptive":
            reference = 0.8 * reference + 0.2 * level
    assert readings[7]["state"] == "new"
    assert readings[8]["state"] == "resolved in this scan"
    return dict(
        drift_flags=[n for n in flags if 11 <= n <= 35],
        post_repair_flags=[n for n in flags if n > 35],
        readings=readings,
    )


def main():
    start = time.perf_counter()
    results = {policy: simulate(policy) for policy in ("fixed", "adaptive", "verified")}
    assert results["verified"]["drift_flags"] == results["fixed"]["drift_flags"]
    assert results["verified"]["drift_flags"] and not results["adaptive"]["drift_flags"]
    assert results["verified"]["readings"][45]["deviation_db"] < 0.2
    assert results["fixed"]["readings"][25]["state"] == "increasing"
    record = dict(
        experiment_id="v4-drift-001",
        agent="6 longitudinal monitoring",
        hypothesis="Indiscriminate adaptation masks a gradual increase in band power.",
        git_commit="b723652",
        sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), Path(history.__file__)]
        },
        dataset="synthetic band power v1",
        split="10 stable, 25 rising, 10 post-repair observations",
        training="none",
        enrollment="median of 5 healthy levels, verified refresh before scan 36 only",
        seed="42, refresh seeds 0 through 4",
        preprocessing="900 to 1100 Hz simulated relative dB, uniform jitter +/-0.1 dB",
        architecture="fixed vs EWMA alpha .2 vs verified, 3 dB illustrative threshold",
        metrics="flagged scan indices, deviations, trend relative to original",
        results=results,
        failures="Adaptive absorbs drift. Original CUSUM persists beyond maintenance.",
        recommendation="Keep immutable original and use explicitly verified updates.",
        runtime_s=time.perf_counter() - start,
        memory_mb=None,
        reproduction="uv run python -m tools.research.v4_drift",
    )
    Path("experiments/v4/drift.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
