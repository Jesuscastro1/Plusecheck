"""Summarize full-source fits and conditional paired intervals, never pool units."""

import csv
import json

import numpy as np
from full_source import ROOT
from report import DEST, boot, write
from screen import OUT, roles
from sklearn.metrics import roc_auc_score


def read(folder, machine, key, seed=42):
    path = folder / f"{key}_{machine}_id_04_{seed}"
    result = json.loads((path / "result.json").read_text())
    expected = roles(machine, "id_04")[2]
    with (path / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(expected) or {r["path"]: int(r["label"]) for r in rows} != expected:
        raise ValueError("Test recordings do not match")
    values = {r["path"]: float(r["mean"]) for r in rows}
    y = np.array(list(expected.values()))
    s = np.array([values[p] for p in expected])
    np.testing.assert_allclose(roc_auc_score(y, s), result["auc"])
    return result, boot(y, s, 42)


def compare():
    rows = []
    for machine in ["fan", "pump"]:
        control, ref = read(ROOT, machine, "V2")
        for key in ["V2", "V3.1"]:
            r, full = read(ROOT, machine, key)
            old, small = read(OUT, machine, key)
            for name, base, draw in [("screen_" + key, old, small), ("full_V2", control, ref)]:
                if name == "full_V2" and key == "V2":
                    continue
                low, high = np.quantile(full - draw, [0.025, 0.975])
                rows.append(dict(**r, control=name, delta=r["auc"] - base["auc"], lo=low, hi=high))
    write("full-source.csv", rows)


def events():
    rows = []
    for budget in ["screen", "full"]:
        with (DEST / ("events.csv" if budget == "screen" else "full-events.csv")).open() as f:
            source = list(csv.DictReader(f))
        for model in ("V2", "V3.1"):
            clips = [r for r in source if r["model"] == model and r["kind"] != "real"]
            positives = [r for r in clips if r["iou"]]
            if len(positives) != 48 or len(clips) != 60:
                raise ValueError("Incomplete event grid")
            tp, fp, fn = [sum(int(r[k]) for r in clips) for k in ("tp", "fp", "fn")]
            for strength in ["0.3", "0.65", "0.9"]:

                def median(field, positive=positives):
                    return np.median([float(r[field]) for r in positive])

                rows.append(
                    dict(
                        budget=budget,
                        model=model,
                        strength=strength,
                        tp=tp,
                        fp=fp,
                        fn=fn,
                        f1=2 * tp / (2 * tp + fp + fn),
                        time_iou=median("iou"),
                        freq_iou=median("frequency_iou"),
                        control_fp_min=sum(int(r["fp"]) for r in clips if not r["iou"]) / 2,
                        gain_db=median("gain_" + strength),
                        target_db=median("target_db_" + strength),
                        si_sdr=median("si_sdr_" + strength),
                    )
                )
    write("strength.csv", rows)


if __name__ == "__main__":
    compare()
    events()
