"""Reproduce development-only personalized baseline and matched RMS control."""

import csv
import hashlib
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from pulsecheck_dsp import personal as p
from pulsecheck_dsp.io import load_wav

from experiments.v4.audit import require_paired, summarize

ROOT = Path(__file__).resolve().parents[2]
FOLDS = ROOT / "ml/data/manifests/attempt4-folds.csv"
RAW = ROOT / "ml/data/raw/mimii"


def load(path):
    audio, sr = load_wav(RAW / path)
    if sr != p.CFG.sr:
        raise ValueError(path)
    return audio


def evaluate(fold, machine, failed):
    tests = {r["path"]: int(r["label"] == "abnormal") for r in fold if r["role"] == "target_test"}
    banks = {}
    for d in range(5):
        paths = [
            r["path"]
            for r in fold
            if r["role"] == "enroll"
            and int(r["draw"]) == d
            and int(r["rank"]) < 5
            and r["label"] == "normal"
        ]
        if len(set(paths)) != 5 or set(paths) & tests.keys() or len(tests) != 208:
            raise ValueError("invalid split")
        ref = p.enroll({q: load(q) for q in paths}, mode="benchmark")
        if "center_db" not in ref:
            failed[machine, d] = ref["state"]
            continue
        center = np.asarray(ref["center_db"], np.float32)[:, None]
        scale = np.maximum(1.4826 * np.asarray(ref["mad_db"], np.float32)[:, None], p.FLOOR_DB)
        banks[d] = ref, center, scale
    print(machine, len(banks), "valid draws", flush=True)
    verified = set()
    for path, label in tests.items():
        x = load(path)
        rejected = not p.check_quality(x, p.CFG.sr, p.QUALITY).passed
        db = None if rejected else p._db(x)
        digest = p._hash(x)
        for d, (ref, center, scale) in banks.items():
            if any(r["sha256"] == digest for r in ref["reviews"].values()):
                raise ValueError("query duplicates enrollment")
            score = None
            if not rejected:
                z = (np.abs(db - center) / scale).ravel()
                k = int(np.ceil(z.size * 0.05))
                score = float(np.partition(z, -k)[-k:].mean())
                if d not in verified:
                    np.testing.assert_allclose(score, p.analyze(ref, x, mode="benchmark")["score"])
                    verified.add(d)
            yield dict(
                machine=machine,
                draw=d,
                query=path,
                label=label,
                score=score,
                rejected=rejected,
                rms=float(np.sqrt(np.mean(x * x))),
            )


def cutoff(rows):
    weights = Counter(
        (r["machine"], r["draw"]) for r in rows if not r["rejected"] and not r["label"]
    )
    machines = Counter(m for m, d in weights)
    mass = 0.0
    for r in sorted(
        (r for r in rows if not r["rejected"] and not r["label"]), key=lambda r: -r["score"]
    ):
        m = r["machine"]
        mass += 1 / (weights[m, r["draw"]] * machines[m] * len(machines))
        if mass > 0.05 + 1e-12:
            return float(np.nextafter(r["score"], np.inf))
    raise ValueError("no normal queries")


def report(rows):
    t = cutoff(rows)
    units = sorted({r["machine"] for r in rows})
    result = summarize(rows, t)
    result["leave_one_out_cutoffs"] = {
        m: cutoff([r for r in rows if r["machine"] != m]) for m in units
    }
    result["family"] = {
        f: summarize([r for r in rows if r["machine"].startswith(f)], t)["macro"]
        for f in ("fan", "pump")
    }
    return result


def main():
    start = time.perf_counter()
    with FOLDS.open() as fp:
        folds = list(csv.DictReader(fp))
    failures = {}
    rows = []
    for family in ("fan", "pump"):
        for target in ("id_00", "id_02", "id_04"):
            subset = [r for r in folds if r["machine_type"] == family and r["target"] == target]
            rows.extend(evaluate(subset, f"{family}/{target}", failures))
    control = [dict(r, score=r["rms"]) for r in rows]
    require_paired(rows, control)
    results = dict(
        experiment_id="v4-dev-001",
        agent="independent audit",
        hypothesis="Personalized robust mel deviation improves on raw RMS.",
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sha256={
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                FOLDS,
                Path(__file__).resolve(),
                Path(p.__file__).resolve(),
                Path(__file__).with_name("audit.py").resolve(),
            ]
        },
        dataset="MIMII 6 dB",
        split="attempt4 development 00/02/04",
        training="none",
        enrollment="five normal clips per draw, ranks 0..4, five frozen draws",
        seed="manifest fixed; machine bootstrap 42",
        preprocessing="channel zero, 16 kHz, quality gate",
        architecture=p.VERSION,
        metrics="macro, unit and cluster intervals per v4-validation",
        failures={f"{m}/{d}": v for (m, d), v in failures.items()},
        attempted_enrollments=30,
        rejected_query_draws=sum(r["rejected"] for r in rows),
        query_draws=len(rows),
        personalized=report(rows),
        rms_control=report(control),
        recommendation="Exploratory only. Require independent sessions and frozen cutoff.",
        runtime_s=time.perf_counter() - start,
        memory_mb=None,
        reproduction="uv run python -m experiments.v4.development",
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
