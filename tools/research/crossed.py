"""Independent duration x active-window SNR screen of personalized spectral peaks."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
from pulsecheck_dsp.config import DEFAULT_FEATURES as CFG
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.pipeline import features_from_wav
from pulsecheck_ml.localization import event_metrics, events
from screen import FOLDS, ROOT, roles

OUTPUT = Path("experiments/phase-2/crossed.csv")
DURATIONS = (64, 256, 1024)
SNRS = (0, 10, 20)


def fixture(clean, seed, kind, ms, snr):
    sr = CFG.sr
    rng = np.random.default_rng(seed)
    n = ms * sr // 1000
    start = int(rng.integers(sr, len(clean) - 2 * sr))
    f = int(rng.integers(400, 4000))
    t = np.arange(n) / sr
    if kind == "hum":
        f = 60
    width = 1000 * 2 / ms
    low, high = f - width, f + width
    if kind == "burst":
        signal = rng.normal(size=n)
        low, high = 0.0, sr / 2
    else:
        drift = 1500 if kind == "sweep" else 0
        high += drift
        signal = np.sin(2 * np.pi * (f * t + drift * t * t * sr / (2 * n)))
    ramp = min(n // 2, sr // 100)
    window = np.hanning(2 * ramp)
    signal[:ramp] *= window[:ramp]
    signal[-ramp:] *= window[ramp:]
    y = clean.copy()
    segment = y[start : start + n]
    signal *= np.linalg.norm(segment) / np.linalg.norm(signal) * 10 ** (-snr / 20)
    segment += signal
    if not np.isclose(
        20
        * np.log10(
            np.linalg.norm(clean[start : start + n])
            / np.linalg.norm(segment - clean[start : start + n])
        ),
        snr,
        atol=0.001,
    ):
        raise ValueError("Incorrect injection level")
    bounds = dict(
        start_seconds=start / sr,
        end_seconds=(start + n) / sr,
        frequency_low_hz=low,
        frequency_high_hz=high,
    )
    return y, bounds


def evaluate(machine):
    tests = roles(machine, "id_04")[2]
    with FOLDS.open() as stream:
        pool = [
            r
            for r in csv.DictReader(stream)
            if r["machine_type"] == machine
            and r["target"] == "id_04"
            and r["role"] == "enroll"
            and r["draw"] == "0"
            and r["label"] == "normal"
        ]
    paths = [r["path"] for r in sorted(pool, key=lambda r: int(r["rank"]))]
    if len(paths) != 50 or len(set(paths)) != 50 or set(paths) & tests.keys():
        raise ValueError("Invalid personal calibration split")
    spectra = np.concatenate([features_from_wav(ROOT / p, CFG) for p in paths[:10]], axis=1)
    center = np.median(spectra, axis=1, keepdims=True)
    scale = (1.4826 * np.median(np.abs(spectra - center), axis=1, keepdims=True)).clip(0.001)

    def heat(x):
        return np.maximum((x - center) / scale, 0)

    peaks = [heat(features_from_wav(ROOT / p, CFG)).max() for p in paths[10:]]
    rank = int(np.ceil(0.95 * (len(peaks) + 1)))
    threshold = float(np.nextafter(sorted(peaks)[rank - 1], np.float32(np.inf)))
    for j, path in enumerate([p for p, label in tests.items() if not label][3:11]):
        clean, sr = load_wav(ROOT / path)
        if sr != CFG.sr or len(clean) != 10 * sr:
            raise ValueError("Unexpected source format")
        grid = product(("tone", "sweep", "burst"), DURATIONS, SNRS)
        seed = 4200 + j
        for kind, ms, snr in [("clean", 0, 0), ("hum", 1024, 10), *grid]:
            y, bounds = (clean, {}) if kind == "clean" else fixture(clean, seed, kind, ms, snr)
            h = heat(log_mel(normalize(y), CFG))
            pred = events(h, CFG, 10, threshold=threshold)
            truth = None if kind in ("clean", "hum") else bounds
            yield dict(
                machine=machine,
                path=path,
                seed=seed,
                kind=kind,
                ms=ms,
                snr_db=snr if ms else "",
                threshold=threshold,
                peak=float(h.max()),
                **bounds,
                **event_metrics(pred, truth, 10),
            )


def summarize(rows):
    tp, fp, fn = [sum(r[k] for r in rows) for k in ("tp", "fp", "fn")]
    ious = [r["iou"] for r in rows if "iou" in r]
    if not ious:
        return f"{fp} false alarms in {len(rows) * 10} seconds"
    return (
        f"F1={2 * tp / (2 * tp + fp + fn):.3f}, IoU={np.median(ious):.3f}, "
        f"freq={np.median([r['frequency_iou'] for r in rows if 'iou' in r]):.3f}, "
        f"tp={tp} fp={fp} fn={fn}"
    )


if __name__ == "__main__":
    results = [r for family in ("fan", "pump") for r in evaluate(family)]
    if len(results) != 464:
        raise ValueError("Incomplete design")
    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, sorted(set().union(*(r.keys() for r in results))), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)
    print("all", summarize(results))
    for key in ("machine", "kind"):
        for value in sorted({r[key] for r in results}):
            print(value, summarize([r for r in results if r[key] == value]))
    for duration, level in product(DURATIONS, SNRS):
        print(
            duration,
            level,
            summarize(
                [r for r in results if r["ms"] == duration and r["snr_db"] == level and "iou" in r]
            ),
        )
