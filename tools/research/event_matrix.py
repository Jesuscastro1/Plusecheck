"""Apply the same event test and forward timing to every screening configuration."""

import csv
import time
from pathlib import Path

import numpy as np
import torch
from listen import Detector
from pulsecheck_dsp.io import load_wav
from pulsecheck_ml import localization as loc
from screen import REG, ROOT, roles


@torch.inference_mode()
def evaluate(key):
    metrics = []
    times = []
    for machine in ["fan", "pump"]:
        d = Detector(key, machine)
        n = 1 + (160000 - d.cfg.n_fft) // d.cfg.hop
        b = torch.zeros((1 + int(np.ceil((n - 32) / 16)), 1, d.cfg.n_mels, 32))
        for i in range(12):
            start = time.perf_counter()
            d.net(b)
            if i >= 2:
                times.append((time.perf_counter() - start) * 1000)
        paths = [p for p, v in roles(machine, "id_04")[2].items() if not v]
        for j, p in enumerate(paths[:3]):
            a, sr = load_wav(ROOT / p)
            for kind in ["clean", *loc.KINDS]:
                wave, truth = (
                    (a, None) if kind == "clean" else loc.inject(a, sr, kind, 42 + j, 10 * j)
                )
                heat = loc.anomaly_heatmap(d.maps(wave)[0], d.ref)
                events = loc.events(heat, d.cfg, 10, threshold=d.threshold)
                metrics.append(loc.event_metrics(events, None if kind == "nuisance" else truth, 10))
    tp, fp, fn = [sum(r[k] for r in metrics) for k in ["tp", "fp", "fn"]]
    return dict(
        forward_ms=np.median(times),
        event_f1=2 * tp / (2 * tp + fp + fn),
        time_iou=np.median([r["iou"] for r in metrics if "iou" in r]),
        frequency_iou=np.median([r["frequency_iou"] for r in metrics if "iou" in r]),
        control_fp_min=sum(r["fp"] for r in metrics if "iou" not in r) / 2,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    path = Path("experiments/phase-2/comparison.csv")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["variant"] not in REG:
            raise ValueError("Unknown model")
        r.update(evaluate(r["variant"]))
        print(r["variant"], r["event_f1"])
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
