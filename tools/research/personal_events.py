"""Matched localization sensitivity on already inspected id_04 fixtures."""

import csv

import numpy as np
import torch
from listen import Detector
from pulsecheck_dsp.io import load_wav
from pulsecheck_ml import localization as loc
from screen import FOLDS, ROOT, roles


def evaluate(machine, model):
    tests = roles(machine, "id_04")[2]
    paths = [p for p, v in tests.items() if not v][:3]
    with FOLDS.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["machine_type"] == machine
            and r["target"] == "id_04"
            and r["role"] == "enroll"
            and r["draw"] == "0"
            and r["label"] == "normal"
        ]
    refs = [r["path"] for r in sorted(rows, key=lambda r: int(r["rank"]))[:10]]
    if len(set(refs)) != 10 or set(refs).intersection(tests):
        raise ValueError("Invalid personal references")
    d = Detector(model, machine)
    maps = [d.maps(load_wav(ROOT / p)[0])[0] for p in refs]
    personal = loc.fit_reference(maps)
    for name, ref, threshold in [
        ("source", d.ref, d.threshold),
        ("threshold", d.ref, None),
        ("both", personal, None),
    ]:
        if threshold is None:
            threshold = float(np.quantile([loc.anomaly_heatmap(m, ref).max() for m in maps], 0.95))
        metrics = []
        for j, path in enumerate(paths):
            clean, sr = load_wav(ROOT / path)
            for kind in ["clean", *loc.KINDS]:
                audio, truth = (
                    (clean, None)
                    if kind == "clean"
                    else loc.inject(clean, sr, kind, 42 + j, 10 * j)
                )
                if kind == "nuisance":
                    truth = None
                h = loc.anomaly_heatmap(d.maps(audio)[0], ref)
                ev = loc.events(h, d.cfg, 10, threshold=threshold)
                metrics.append(loc.event_metrics(ev, truth, 10))
        tp, fp, fn = [sum(m[k] for m in metrics) for k in ("tp", "fp", "fn")]
        neg = sum(m["fp"] for m in metrics if "iou" not in m)
        iou = np.median([m["iou"] for m in metrics if "iou" in m])
        print(
            f"| {machine} | {model} | {name} | {threshold:.2f} | {tp} | {fp} | {neg} | "
            f"{2 * tp / (2 * tp + fp + fn):.3f} | {iou:.3f} |",
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for family in ("fan", "pump"):
        for key in ("V2", "V3.1"):
            evaluate(family, key)
