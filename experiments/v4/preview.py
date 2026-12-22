"""Measure the actual UI event rule separately from recording ROC thresholds."""

import csv
import json
import time
from pathlib import Path

import numpy as np
from pulsecheck_dsp import personal

from .development import FOLDS, load


def run():
    start = time.perf_counter()
    with FOLDS.open() as f:
        rows = list(csv.DictReader(f))
    rng = np.random.default_rng(42)
    results = {}
    for family in ("fan", "pump"):
        for target in ("id_00", "id_02", "id_04"):
            fold = [r for r in rows if r["machine_type"] == family and r["target"] == target]
            refs = {
                r["path"]: load(r["path"])
                for r in fold
                if r["role"] == "enroll" and r["draw"] == "0" and int(r["rank"]) < 5
            }
            assert len(refs) == 5
            profile = personal.enroll(refs, mode="fixed")
            outcomes = {}
            for r in fold:
                if r["role"] != "target_test":
                    continue
                assert r["path"] not in refs
                x = load(r["path"])
                variants = {"original": x}
                if r["label"] == "normal":
                    noise = rng.normal(size=len(x)).astype("float32")
                    variants.update(
                        half_gain=x * 0.5, noise_20db=x + noise * np.sqrt(np.mean(x * x)) * 0.1
                    )
                for kind, query in variants.items():
                    summary = outcomes.setdefault(
                        kind + "_" + r["label"], dict(count=0, flagged=0, rejected=0)
                    )
                    summary["count"] += 1
                    try:
                        a = personal.analyze(profile, query, mode="fixed")
                        summary["flagged"] += int(bool(a["events"]))
                    except ValueError:
                        summary["rejected"] += 1
            results[f"{family}/{target}"] = outcomes
            print(family, target, outcomes, flush=True)
    out = dict(
        experiment_id="v4-preview-001",
        agent="integration",
        hypothesis="Any local event could support a recording-level alert",
        git="b723652 plus V4 personal module",
        dataset="MIMII +6dB",
        split=FOLDS.name,
        training=None,
        enrollment="5 healthy, draw zero",
        seed=42,
        preprocessing="16 kHz channel 0, original, 0.5 gain or synthetic 20 dB Gaussian noise",
        architecture="mel-db-1",
        metrics="recordings with any event by condition and label",
        runtime_s=time.perf_counter() - start,
        memory=None,
        results=results,
        failure_cases="Artificial perturbations, one reference draw, no real event labels",
        recommendation="Use events only for listening, never as a diagnosis",
        command="python -m experiments.v4.preview",
    )
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
