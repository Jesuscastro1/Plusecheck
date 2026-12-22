"""Matched acoustic feature controls, development machines only."""

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import hilbert, welch
from sklearn.metrics import roc_auc_score

from experiments.v4.development import FOLDS, load


def features(x):
    power = np.mean(x.astype(float) ** 2)
    if power <= 0:
        raise ValueError("silent clip")
    f, w = welch(x, fs=16000, nperseg=1024)
    _, env = welch(abs(hilbert(x)), fs=16000, nperseg=4096)
    weights = w / w.sum()
    center = f @ weights
    width = np.sqrt((f - center) ** 2 @ weights)
    kurt = ((f - center) / width) ** 4 @ weights
    db = 10 * np.log10(power)
    raw = 10 * np.log10(np.maximum(w[1:], 1e-24))
    envelope = 10 * np.log10(np.maximum(env[1:257], 1e-24))
    return dict(
        rms=[db],
        centroid=[center],
        bandwidth=[width],
        kurtosis=[kurt],
        welch=raw,
        normalized=raw - db,
        envelope=envelope,
        envelope_normalized=envelope - db,
    )


def scores(refs, tests):
    result = {}
    fused = []
    for key in refs[0]:
        a = np.array([r[key] for r in refs], dtype=float)
        x = np.array([r[key] for r in tests], dtype=float)
        med = np.median(a, axis=0)
        result[key] = np.mean(abs(x - med), axis=1)
        if key in {"welch", "normalized", "envelope_normalized"}:
            distances = np.abs(x[:, None, :] - a[None, :, :]).mean(axis=-1)
            result[key + "_nearest"] = distances.min(axis=1)
            scale = np.maximum(2.0, 1.4826 * np.median(abs(a - med), axis=0))
            result[key + "_mad"] = np.mean(abs(x - med) / scale, axis=1)
            fused.append(result[key])
    result["combined"] = np.mean(fused, axis=0)
    return result


def evaluate(rows):
    refs = sorted(
        [
            r
            for r in rows
            if r["role"] == "enroll"
            and r["draw"] == "0"
            and int(r["rank"]) < 5
            and r["label"] == "normal"
        ],
        key=lambda r: int(r["rank"]),
    )
    tests = [r for r in rows if r["role"] == "target_test"]
    assert len(refs) == 5 and len(tests) == 208 and len({r["path"] for r in refs + tests}) == 213
    bank = [load(r["path"]) for r in refs]
    fingerprints = {hashlib.sha256(x.tobytes()).digest() for x in bank}
    assert len(fingerprints) == 5
    queries = []
    for row in tests:
        x = load(row["path"])
        assert hashlib.sha256(x.tobytes()).digest() not in fingerprints
        queries.append(features(x))
    labels = [int(r["label"] == "abnormal") for r in tests]
    result = {}
    for count in [0, 1, 2]:
        altered = []
        for i, x in enumerate(bank):
            if i < count:
                x = x + np.sqrt(2 * np.mean(x**2)) * np.sin(
                    2 * np.pi * 1000 * np.arange(len(x)) / 16000
                )
            altered.append(features(x))
        result[str(20 * count)] = {
            k: float(roc_auc_score(labels, v)) for k, v in scores(altered, queries).items()
        }
    return dict(positive=sum(labels), negative=len(labels) - sum(labels), auc=result)


def main():
    start = time.perf_counter()
    with FOLDS.open() as fp:
        rows = list(csv.DictReader(fp))
    units = {}
    for family in ("fan", "pump"):
        for unit in ("id_00", "id_02", "id_04"):
            key = family + "/" + unit
            units[key] = evaluate(
                [r for r in rows if r["machine_type"] == family and r["target"] == unit]
            )
            print(key, flush=True)
    macro = {
        level: {
            k: float(np.mean([r["auc"][level][k] for r in units.values()]))
            for k in units["fan/id_00"]["auc"][level]
        }
        for level in ("0", "20", "40")
    }
    record = dict(
        experiment_id="v4-features-001",
        agent="1 enrollment controls",
        hypothesis="Normalization and median profiles limit level and contamination effects.",
        git_commit="b723652",
        dataset="MIMII 6 dB",
        split="attempt4 development 00/02/04",
        enrollment="draw 0 ranks 0..4 normal. Corrupt first 0/1/2 with 1 kHz sine at signal RMS.",
        training="none",
        seed="deterministic draw 0",
        preprocessing="16 kHz channel zero",
        architecture="Welch 1024, Hilbert envelope Welch 4096 through 1 kHz, spectral moments",
        metrics="ROC AUC within unit then equal-weight mean",
        runtime_s=time.perf_counter() - start,
        sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), FOLDS]
        },
        memory_mb=None,
        results=dict(units=units, macro=macro),
        failures="Artificial tone only. No independent session labels or operating modes.",
        recommendation="Validate on new sessions before adoption.",
        reproduction="uv run python -m tools.research.v4_features",
    )
    Path("experiments/v4/features.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf8"
    )
    print({k: [round(v[k], 4) for v in macro.values()] for k in macro["0"]})


if __name__ == "__main__":
    main()
