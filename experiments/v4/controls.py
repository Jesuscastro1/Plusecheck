"""Paired, five-draw clean reference controls with cross-fitted cutoffs."""

import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from experiments.v4 import audit, thresholds
from experiments.v4 import development as dev
from tools.research import v4_features as vf

METHODS = ("envelope", "welch_nearest", "rms")


def evaluate(fold, machine, rows):
    tests = [r for r in fold if r["role"] == "target_test"]
    queries = []
    hashes = set()
    for r in tests:
        x = dev.load(r["path"])
        hashes.add(hashlib.sha256(x.tobytes()).digest())
        queries.append(vf.features(x))
    if len(hashes) != 208:
        raise ValueError("nonunique query audio")
    for d in range(5):
        refs = [
            dev.load(r["path"])
            for r in fold
            if r["role"] == "enroll"
            and r["label"] == "normal"
            and int(r["draw"]) == d
            and int(r["rank"]) < 5
        ]
        bank = {hashlib.sha256(x.tobytes()).digest() for x in refs}
        if len(refs) != 5 or len(bank) != 5 or bank & hashes:
            raise ValueError("invalid enrollment or query overlap")
        scores = vf.scores([vf.features(x) for x in refs], queries)
        for k in METHODS:
            rows[k].extend(
                dict(
                    machine=machine,
                    query=r["path"],
                    draw=d,
                    label=int(r["label"] == "abnormal"),
                    score=float(score),
                    rejected=False,
                )
                for r, score in zip(tests, scores[k], strict=True)
            )


def main():
    start = time.perf_counter()
    with dev.FOLDS.open() as fp:
        folds = list(csv.DictReader(fp))
    rows = {k: [] for k in METHODS}
    for family in ("fan", "pump"):
        for target in ("id_00", "id_02", "id_04"):
            fold = [r for r in folds if r["machine_type"] == family and r["target"] == target]
            evaluate(fold, f"{family}/{target}", rows)
    results = {}
    for name, values in rows.items():
        audit.require_paired(rows["envelope"], values)
        result = thresholds.crossfit(values)
        auc = {m: d["held_out"]["auc"] for m, d in result["units"].items()}
        result["family_auc"] = {
            f: float(np.mean([v for m, v in auc.items() if m.startswith(f)]))
            for f in ("fan", "pump")
        }
        result["worst_auc"] = min(auc.values())
        result["draw0_auc"] = audit.summarize([r for r in values if r["draw"] == 0], 0)["macro"][
            "auc"
        ]
        results[name] = result
    files = [
        dev.FOLDS,
        Path(__file__).resolve(),
        *(Path(m.__file__).resolve() for m in [vf, dev, thresholds, audit]),
    ]
    result = dict(
        experiment_id="v4-dev-004",
        agent="independent audit",
        hypothesis="Clean reference feature control rankings transfer across five draws.",
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sha256={
            str(path.relative_to(dev.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
        dataset="MIMII 6 dB",
        split="attempt4 dev 00/02/04 fan and pump, leave one unit out",
        training="calibrate macro FPR <=5% on other five units only",
        enrollment="5 x 10s healthy clips per draw, 5 draws; no synthetic contamination",
        seed="frozen ranks; machine bootstrap 42",
        preprocessing="channel 0 16 kHz full ten seconds",
        architecture="median envelope, nearest Welch, absolute delta from median RMS dB",
        metrics="cross-fit operating points; intervals conditional on fitted thresholds",
        results=results,
        failures="See units above FPR limit. No additional quality screening.",
        recommendation="Require independent machine and session calibration before deployment",
        runtime_s=time.perf_counter() - start,
        memory_mb=None,
        reproduction="uv run python -m experiments.v4.controls",
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
