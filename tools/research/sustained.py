"""Fixed positive-z RMS pooling versus peak on the crossed fixture manifest."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
from crossed import CFG, DURATIONS, OUTPUT, SNRS, fixture, summarize
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import log_mel, mel_centers
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.pipeline import features_from_wav
from pulsecheck_ml.localization import event_metrics, events
from scipy.ndimage import uniform_filter
from screen import FOLDS, ROOT, roles


def pooled(h):
    energy = uniform_filter(np.square(h, dtype=np.float64), size=(3, 5), mode="reflect")
    return np.sqrt(energy.clip(0)).astype(np.float32)


def concentration(h, bounds):
    edges = mel_centers(CFG)
    starts = np.arange(h.shape[1]) * CFG.hop / CFG.sr
    time = (starts < bounds["end_seconds"]) & (
        starts + CFG.n_fft / CFG.sr > bounds["start_seconds"]
    )
    freq = (edges[:-2] < bounds["frequency_high_hz"]) & (edges[2:] > bounds["frequency_low_hz"])
    energy = np.square(h, dtype=np.float64)
    return float(energy[np.ix_(freq, time)].sum() / max(energy.sum(), 1e-12))


def evaluate(machine, rows):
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
        raise ValueError("Invalid calibration split")
    spectra = np.concatenate([features_from_wav(ROOT / p, CFG) for p in paths[:10]], axis=1)
    center = np.median(spectra, axis=1, keepdims=True)
    scale = (1.4826 * np.median(np.abs(spectra - center), axis=1, keepdims=True)).clip(0.001)

    def heat(x):
        return np.maximum((x - center) / scale, 0)

    peaks = [pooled(heat(features_from_wav(ROOT / p, CFG))).max() for p in paths[10:]]
    threshold = float(np.nextafter(sorted(peaks)[38], np.float32(np.inf)))
    for r in rows:
        if r["machine"] != machine:
            continue
        path, kind = r["path"], r["kind"]
        if tests[path] != 0:
            raise ValueError("Expected normal source")
        clean, sr = load_wav(ROOT / path)
        if sr != CFG.sr:
            raise ValueError("Source rate changed")
        y, bounds = (
            (clean, {})
            if kind == "clean"
            else fixture(clean, int(r["seed"]), kind, int(r["ms"]), int(r["snr_db"]))
        )
        h = heat(log_mel(normalize(y), CFG))
        truth = None if kind in ("clean", "hum") else bounds
        raw = event_metrics(events(h, CFG, 10, threshold=float(r["threshold"])), truth, 10)
        for key, value in {**bounds, **raw, "peak": float(h.max())}.items():
            if not np.isclose(value, float(r[key])):
                raise ValueError(f"Crossed replay mismatch for {key}")
        g = pooled(h)
        values = event_metrics(events(g, CFG, 10, threshold=threshold), truth, 10)
        if truth:
            values.update(mass=concentration(g, bounds), raw_mass=concentration(h, bounds))
        yield dict(
            machine=machine,
            path=path,
            kind=kind,
            seed=r["seed"],
            ms=r["ms"],
            snr_db=r["snr_db"],
            threshold=threshold,
            peak=float(g.max()),
            **bounds,
            **values,
            **{f"raw_{k}": v for k, v in raw.items()},
        )


def report(name, rows):
    print(name, summarize(rows))
    if any("mass" in r for r in rows):
        print(
            "mean mass",
            *[round(np.mean([r[k] for r in rows if k in r]), 6) for k in ("raw_mass", "mass")],
        )


if __name__ == "__main__":
    with OUTPUT.open() as stream:
        data = list(csv.DictReader(stream))
    rows = [r for family in ("fan", "pump") for r in evaluate(family, data)]
    if len(rows) != 464:
        raise ValueError("Incomplete study")
    with Path("experiments/phase-2/sustained.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, sorted(set().union(*(r.keys() for r in rows))), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    report("all", rows)
    for key in ("machine", "kind"):
        for value in sorted({r[key] for r in rows}):
            report(value, [r for r in rows if r[key] == value])
    for ms, snr in product(DURATIONS, SNRS):
        report(
            (ms, snr),
            [r for r in rows if r["ms"] == str(ms) and r["snr_db"] == str(snr) and "mass" in r],
        )
