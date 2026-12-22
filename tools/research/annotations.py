"""Offline, blinded annotation pack and one-to-one event scoring for development audio."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from full_source import ROOT as MODELS
from listen import Detector
from pulsecheck_dsp.io import load_wav
from pulsecheck_ml.localization import anomaly_heatmap, events
from scipy.optimize import linear_sum_assignment
from screen import ROOT, digest, roles

BASE = Path("ml/artifacts/annotation")
PACK = BASE / "review"
FIELDS = ["clip", "decision", "onset_s", "offset_s", "low_hz", "high_hz"]


def prepare():
    rng = np.random.default_rng(2026)
    selected = []
    for machine in ("fan", "pump"):
        tests = roles(machine, "id_04")[2]
        for label in (0, 1):
            candidates = [p for p, y in tests.items() if y == label][11:]
            selected.extend((machine, p) for p in rng.choice(candidates, 6, replace=False))
    rng.shuffle(selected)
    PACK.mkdir(exist_ok=True, parents=True)
    manifest = {}
    for i, (machine, p) in enumerate(selected):
        a, sr = load_wav(ROOT / p)
        assert sr == 16000 and len(a) == 160000
        key = f"clip{i + 1:02d}"
        path = PACK / f"{key}.wav"
        sf.write(path, a, sr, subtype="PCM_16")
        manifest[key] = dict(machine=machine, source=p, sha256=digest(path.read_bytes()))
    with (PACK / "blank.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows([key, "pending", "", "", "", ""] for key in manifest)
    (BASE / "private.json").write_text(json.dumps(manifest, indent=2))
    out = {}
    for machine in ("fan", "pump"):
        for name in ("V2", "V3.1"):
            detector = Detector(name, machine, MODELS)
            for key, r in manifest.items():
                if r["machine"] != machine:
                    continue
                a, _ = load_wav(PACK / f"{key}.wav")
                heat = anomaly_heatmap(detector.maps(a)[0], detector.ref)
                pred = events(heat, detector.cfg, 10, threshold=detector.threshold)
                out.setdefault(key, {})[name] = [
                    [
                        e["start_seconds"],
                        e["end_seconds"],
                        e["frequency_low_hz"],
                        e["frequency_high_hz"],
                    ]
                    for e in pred
                ]
    (BASE / "predictions.json").write_text(json.dumps(out, indent=2))
    print(len(out), "clips prepared. Human review pending.")


def parse(rows, expected):
    labels = {}
    for r in rows:
        k = r["clip"]
        if k not in expected or r["decision"] not in ("event", "none", "uncertain"):
            raise ValueError("Unexpected clip or incomplete review")
        values = [r[f] for f in FIELDS[2:]]
        if r["decision"] != "event":
            if k in labels or any(values):
                raise ValueError("Conflicting annotation")
            labels[k] = None if r["decision"] == "uncertain" else []
        else:
            a, b, lo, hi = map(float, values)
            if not (0 <= a < b <= 10 and 0 <= lo < hi <= 8000):
                raise ValueError("Invalid time or frequency bounds")
            if k in labels and not labels[k]:
                raise ValueError("Conflicting annotation")
            boxes = labels.setdefault(k, [])
            if [a, b, lo, hi] in boxes:
                raise ValueError("Duplicate event")
            boxes.append([a, b, lo, hi])
    if set(labels) != set(expected):
        raise ValueError("Missing reviewed recordings")
    return labels


def iou(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0])) / (max(a[1], b[1]) - min(a[0], b[0]))


def match(truth, pred):
    if not truth or not pred:
        return []
    t = np.array([[iou(x, y) for y in pred] for x in truth])
    weight = np.where(t >= 0.5, 1 + t / (1 + min(t.shape)), 0)
    i, j = linear_sum_assignment(weight, maximize=True)
    return [
        (t[a, b], iou(truth[a][2:], pred[b][2:]))
        for a, b in zip(i, j, strict=True)
        if t[a, b] >= 0.5
    ]


def score(path):
    manifest = json.loads((BASE / "private.json").read_text())
    pred = json.loads((BASE / "predictions.json").read_text())
    with path.open(encoding="utf-8-sig") as f:
        labels = parse(csv.DictReader(f), manifest)
    for k, info in manifest.items():
        if info["sha256"] != digest((PACK / f"{k}.wav").read_bytes()):
            raise ValueError("Recording changed")
    for name in ("V2", "V3.1"):
        pairs = []
        n = t = p = 0
        for key, truth in labels.items():
            if truth is not None:
                n += 1
                t += len(truth)
                p += len(pred[key][name])
                pairs.extend(match(truth, pred[key][name]))
        if not t:
            raise ValueError("No reviewed events")
        print(
            name,
            dict(
                clips=n,
                excluded=len(labels) - n,
                tp=len(pairs),
                fn=t - len(pairs),
                fp=p - len(pairs),
                f1=2 * len(pairs) / (t + p),
                false_alarms_min=(p - len(pairs)) * 6 / n,
                matched_median_iou=np.median(pairs, axis=0).tolist() if pairs else None,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adjudicated", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.adjudicated:
        score(args.adjudicated)
    else:
        prepare()
