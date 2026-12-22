"""Replay shape.csv with disjoint calibration, explicit floor and paired match rules."""

import csv
import os
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import soundfile as sf
import torch
from crossed import CFG, fixture
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import log_mel, mel_centers
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.pipeline import features_from_wav
from pulsecheck_ml.localization import event_metrics, events
from screen import FOLDS, ROOT, roles
from shape import H, N, evidence, logpower

OUT = Path("experiments/phase-2.1")
SOURCE = Path("experiments/phase-2/shape.csv")
Q = {"50": 0.5, "75": 0.75, "90": 0.9, "95": 0.95, "99": 0.99, "100": 1.0}


def save(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, sorted(set().union(*(r.keys() for r in rows))), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def examples(machine, unit):
    tests = roles(machine, unit)[2]
    with SOURCE.open() as f:
        for row in csv.DictReader(f):
            if (row["machine"], row["unit"]) != (machine, unit):
                continue
            assert tests[row["path"]] == 0
            clean, sr = load_wav(ROOT / row["path"])
            assert sr == 16000 and clean.size == 160000
            kind = row["kind"]
            data = {k: row[k] for k in ["machine", "unit", "path", "kind", "ms", "snr_db", "seed"]}
            mixed, truth = (
                (clean, None)
                if kind == "clean"
                else fixture(clean, int(row["seed"]), kind, int(row["ms"]), int(row["snr_db"]))
            )
            if kind == "hum":
                truth = None
            yield data, clean, mixed, truth, row


def matched(detections, truth, meta):
    metrics = event_metrics(detections, truth, 10)
    tp = metrics["tp"]
    if truth and meta["kind"] == "burst" and int(meta["ms"]) == 64:
        tp = int(
            any(abs(e["start_seconds"] - truth["start_seconds"]) <= 0.100000001 for e in detections)
        )
    return dict(
        old_tp=metrics["tp"],
        tp=tp,
        fp=len(detections) - tp,
        fn=int(truth is not None) - tp,
        iou=metrics.get("iou", ""),
        frequency_iou=metrics.get("frequency_iou", ""),
    )


@lru_cache(maxsize=2)
def cached_examples(machine, unit, cfg):
    return [
        (data, log_mel(normalize(mixed, cfg.gain_db), cfg), truth)
        for data, _, mixed, truth, _ in examples(machine, unit)
    ]


def evaluate_model(machine, unit, cfg, heat_fn, thresholds):
    """Pass raw log-Mel to heat_fn and a mapping of frozen thresholds."""
    for data, mel, truth in cached_examples(machine, unit, cfg):
        heat = heat_fn(mel.copy())
        mass = ""
        if truth:
            freq, time = region(truth, cfg)
            power = np.square(heat, dtype=np.float64)
            mass = float(power[freq, time].sum() / max(power[:, time.ravel()].sum(), 1e-30))
        for key, threshold in thresholds.items():
            detected = events(heat, cfg, 10, threshold=float(threshold))
            yield dict(
                **data,
                quantile=key,
                threshold=threshold,
                frequency_mass=mass,
                **matched(detected, truth, data),
            )


def region(truth, cfg=CFG):
    edges = mel_centers(cfg)
    freq = (edges[:-2] < truth["frequency_high_hz"]) & (edges[2:] > truth["frequency_low_hz"])
    starts = np.arange(0, 10 * cfg.sr - cfg.n_fft + 1, cfg.hop)
    time = (starts < round(truth["end_seconds"] * cfg.sr)) & (
        starts + cfg.n_fft > round(truth["start_seconds"] * cfg.sr)
    )
    return np.ix_(freq, time)


def oracle(truth):
    indices = region(truth)[1].ravel()
    return (
        (truth["end_seconds"] - truth["start_seconds"])
        * CFG.sr
        / (CFG.n_fft + CFG.hop * (indices[-1] - indices[0]))
    )


def check_loader(clean, mixed, truth):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "probe.wav"
        sf.write(path, np.column_stack([mixed, clean]), CFG.sr, subtype="FLOAT")
        np.testing.assert_array_equal(load_wav(path)[0], mixed)
        np.testing.assert_array_equal(load_wav(path, channel=1)[0], clean)
        x = features_from_wav(path, CFG)
        np.testing.assert_allclose(x, log_mel(normalize(mixed), CFG))
        diff = np.abs(x - log_mel(normalize(clean), CFG))
        inside = diff[region(truth)]
        return dict(
            inside_peak=inside.max(),
            inside_mean=inside.mean(),
            outside_time_peak=diff[
                :, np.delete(np.arange(diff.shape[1]), region(truth)[1].ravel())
            ].max(),
        )


def bank(machine, unit):
    with FOLDS.open() as f:
        pool = [
            r
            for r in csv.DictReader(f)
            if r["machine_type"] == machine
            and r["target"] == unit
            and r["role"] == "enroll"
            and r["draw"] == "0"
            and r["label"] == "normal"
        ]
    paths = [r["path"] for r in sorted(pool, key=lambda r: int(r["rank"]))]
    assert len(set(paths)) == len(paths) == 50 and not set(paths) & roles(machine, unit)[2].keys()
    return [load_wav(ROOT / p)[0] for p in paths]


def deviation(clips):
    x = np.concatenate([log_mel(normalize(c), CFG) for c in clips[:10]], axis=1)
    median = np.median(x, axis=1, keepdims=True)
    mad = (1.4826 * np.median(np.abs(x - median), axis=1, keepdims=True)).clip(0.001)

    def heat(mel):
        return np.abs(mel - median) / mad

    return heat


def shape_scores(clips):
    x = np.concatenate([logpower(c) for c in clips[:10]])
    floor = np.median(x, axis=0)
    values = evidence(x, floor)
    median = np.median(values, axis=0)
    mad = (1.4826 * np.median(np.abs(values - median), axis=0)).clip(0.001)

    def score(wav):
        return ((evidence(logpower(wav), floor) - median) / mad).max(1)

    return score


def shape_events(s, limit):
    active = np.flatnonzero(s > limit * 0.5)
    return [
        dict(
            start_seconds=g[0] * H / 16000,
            end_seconds=(g[-1] * H + N) / 16000,
            frequency_low_hz=0,
            frequency_high_hz=8000,
        )
        for g in np.split(active, np.flatnonzero(np.diff(active) > 5) + 1)
        if len(g) and s[g].max() > limit
    ]


def analyze():
    rows = []
    calibration = []
    signals = []
    rng = np.random.default_rng(42)
    selected = set(rng.choice(1296, 20, replace=False))
    for unit in ["id_04", "id_00", "id_02"]:
        for machine in ["fan", "pump"]:
            clips = bank(machine, unit)
            heat = deviation(clips)
            score = shape_scores(clips)
            methods = {"shape": score, "MAD": lambda a, heat=heat: heat(log_mel(normalize(a), CFG))}
            limits = {}
            for method, fn in methods.items():
                maps = [fn(c) for c in clips[10:]]
                peaks = [x.max() for x in maps]
                limits[method] = {q: float(np.quantile(peaks, p)) for q, p in Q.items()}
                for i, x in enumerate(maps):
                    calibration.append(
                        dict(
                            machine=machine,
                            unit=unit,
                            method=method,
                            rank=i + 10,
                            median=np.median(x),
                            p95=np.quantile(x, 0.95),
                            p99=np.quantile(x, 0.99),
                            peak=x.max(),
                        )
                    )
            limits["shape"]["legacy"] = float(sorted(x["peak"] for x in calibration[-80:-40])[38])
            for meta, clean, mixed, truth, raw in examples(machine, unit):
                if truth:
                    ix = region(truth)

                    def power(a, ix=ix):
                        return np.maximum(
                            np.exp(log_mel(normalize(a), CFG)[ix].astype("d")) - CFG.epsilon, 0
                        ).sum()

                    snr = 10 * np.log10(power(mixed - clean) / power(clean))
                    check = check_loader(clean, mixed, truth) if len(signals) in selected else {}
                    signals.append(
                        dict(
                            **meta,
                            **truth,
                            snr=snr,
                            below=int(snr < 0),
                            oracle_iou=oracle(truth),
                            tail=int(truth["end_seconds"] > 9.76),
                            **check,
                        )
                    )
                for method, fn in methods.items():
                    values = fn(mixed)
                    for q, limit in limits[method].items():
                        det = (
                            shape_events(values, limit)
                            if method == "shape"
                            else events(values, CFG, 10, threshold=limit)
                        )
                        metrics = matched(det, truth, meta)
                        if method == "shape":
                            metrics.pop("frequency_iou")
                        if q == "legacy":
                            assert np.isclose(limit, float(raw["threshold"]))
                            assert metrics["old_tp"] == int(raw["tp"])
                            assert len(det) == int(raw["tp"]) + int(raw["fp"])
                        rows.append(
                            dict(
                                **meta,
                                method=method,
                                quantile=q,
                                threshold=limit,
                                snr=snr if truth else "",
                                **metrics,
                            )
                        )
            print(machine, unit, len(rows), flush=True)
    assert len(signals) == 1296
    save("event-diagnostics", signals)
    save("event-sweep", rows)
    save("event-calibration", calibration)
    return signals, rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    analyze()
