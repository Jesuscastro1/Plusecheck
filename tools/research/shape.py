"""A predeclared, model-free spectral localization control on development fixtures."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
from crossed import DURATIONS, SNRS, fixture, summarize
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.normalize import normalize
from pulsecheck_ml.localization import event_metrics
from screen import FOLDS, ROOT, roles

N = 512
H = 128
SR = 16000
WINDOW = np.hanning(N + 1)[:-1].astype("f")


def logpower(audio):
    frames = np.lib.stride_tricks.sliding_window_view(normalize(audio), N)[::H]
    return np.log(np.abs(np.fft.rfft(frames * WINDOW)[:, 1:]) ** 2 + 1e-10)


def evidence(power, reference):
    relative = power - reference
    return np.stack([relative.max(1), relative.mean(1)], 1)


def fit(paths):
    reference = np.concatenate([logpower(load_wav(ROOT / p)[0]) for p in paths[:10]])
    floor = np.median(reference, axis=0)
    values = evidence(reference, floor)
    center = np.median(values, axis=0)
    dev = np.maximum(0.001, 1.4826 * np.median(np.abs(values - center), axis=0))

    def scores(x):
        return (evidence(x, floor) - center) / dev

    limit = sorted(scores(logpower(load_wav(ROOT / p)[0])).max() for p in paths[10:])[38]

    def detect(audio):
        power = logpower(audio)
        z = scores(power)
        s = z.max(1)
        active = np.flatnonzero(s > limit * 0.5)
        result = []
        for g in np.split(active, np.flatnonzero(np.diff(active) > 5) + 1):
            if not g.size or s[g].max() <= limit:
                continue
            peak = g[np.argmax(s[g])]
            if z[peak, 1] >= z[peak, 0]:
                lo, hi = 0, SR / 2
            else:
                ridge = (power[g] - floor).argmax(1) + 1
                lo = max(0, (np.percentile(ridge, 5) - 1) * SR / N)
                hi = min(SR / 2, (np.percentile(ridge, 95) + 1) * SR / N)
            result.append(
                dict(
                    start_seconds=g[0] * H / SR,
                    end_seconds=(g[-1] * H + N) / SR,
                    frequency_low_hz=lo,
                    frequency_high_hz=hi,
                )
            )
        return result

    return detect, limit


def run(m, t):
    test = roles(m, t)[2]
    with FOLDS.open() as f:
        pool = [
            r
            for r in csv.DictReader(f)
            if r["machine_type"] == m
            and r["target"] == t
            and r["role"] == "enroll"
            and r["draw"] == "0"
            and r["label"] == "normal"
        ]
    paths = [r["path"] for r in sorted(pool, key=lambda r: int(r["rank"]))]
    if len(set(paths)) != 50 or set(paths) & test.keys():
        raise ValueError("Reference leak")
    detect, limit = fit(paths)
    for j, p in enumerate([p for p, v in test.items() if not v][3:11]):
        a, sr = load_wav(ROOT / p)
        assert sr == SR
        for kind, ms, snr in [
            ("clean", 0, 0),
            ("hum", 1024, 10),
            *product(["tone", "sweep", "burst"], DURATIONS, SNRS),
        ]:
            b, truth = (a, None) if kind == "clean" else fixture(a, 4200 + j, kind, ms, snr)
            if kind == "hum":
                truth = None
            yield dict(
                machine=m,
                unit=t,
                path=p,
                kind=kind,
                ms=ms,
                snr_db=snr,
                seed=4200 + j,
                threshold=limit,
                **event_metrics(detect(b), truth, 10),
            )


if __name__ == "__main__":
    rows = []
    for unit in ["id_04", "id_00", "id_02"]:
        for family in ["fan", "pump"]:
            items = list(run(family, unit))
            print(unit, family, summarize(items))
            rows.extend(items)
    assert len(rows) == 1392
    print("all", summarize(rows))
    print("paired", summarize(rows[:464]))
    print("replication", summarize(rows[464:]))
    with Path("experiments/phase-2/shape.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)
