"""Measure localization drift from polyphase INT8 using identical input and thresholds."""

import csv
from pathlib import Path

import numpy as np
import torch
from int8 import folded, quantized
from listen import Detector
from polyphase import rewrite
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.windows import patches
from pulsecheck_ml import localization as loc
from screen import ROOT, feature, roles


@torch.inference_mode()
def evaluate(key, machine):
    d = Detector(key, machine)
    train, val, tests = roles(machine, "id_04")

    def inputs(p):
        x = (feature(p, d.cfg) - d.mu) / d.sd
        return torch.from_numpy(patches(x)[0])[:, None]

    native = d.net
    q = quantized(rewrite(folded(native)), [inputs(p) for p in train])
    d.net = q
    refs = [d.maps(load_wav(ROOT / p)[0])[0] for p in val]
    updated = loc.fit_reference(refs)
    threshold = float(np.quantile([loc.anomaly_heatmap(r, updated).max() for r in refs], 0.95))
    for j, p in enumerate([p for p, v in tests.items() if not v][:3]):
        clean, sr = load_wav(ROOT / p)
        for kind in ["clean", *loc.KINDS]:
            wave, truth = (
                (clean, None) if kind == "clean" else loc.inject(clean, sr, kind, 42 + j, 10 * j)
            )
            if kind == "nuisance":
                truth = None
            for mode, net, ref, limit in [
                ("fp32", native, d.ref, d.threshold),
                ("int8", q, d.ref, d.threshold),
                ("int8_source_refit", q, updated, threshold),
            ]:
                d.net = net
                heat = loc.anomaly_heatmap(d.maps(wave)[0], ref)
                ev = loc.events(heat, d.cfg, 10, threshold=limit)
                yield dict(
                    model=key,
                    machine=machine,
                    mode=mode,
                    draw=j,
                    kind=kind,
                    threshold=limit,
                    **loc.event_metrics(ev, truth, 10),
                )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.quantized.engine = "onednn"
    dest = Path("experiments/phase-2")
    with (dest / "events.csv").open() as f:
        baseline = {
            (r["model"], r["machine"], int(r["draw"]), r["kind"]): r for r in csv.DictReader(f)
        }
    rows = [r for k in ["V2", "V3.1"] for m in ["fan", "pump"] for r in evaluate(k, m)]
    for r in rows:
        if r["mode"] == "fp32":
            old = baseline[r["model"], r["machine"], r["draw"], r["kind"]]
            assert all(int(old[k]) == r[k] for k in ("tp", "fp", "fn"))
    for name in ["V2", "V3.1"]:
        for mode in ["fp32", "int8", "int8_source_refit"]:
            items = [r for r in rows if r["model"] == name and r["mode"] == mode]
            tp, fp, fn = [sum(r[k] for r in items) for k in ("tp", "fp", "fn")]
            print(
                name,
                mode,
                tp,
                fp,
                fn,
                2 * tp / (2 * tp + fp + fn),
                sum(r["fp"] for r in items if "iou" not in r) / 2,
                np.median([r["iou"] for r in items if "iou" in r]),
            )
    with (dest / "int8-events.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)
