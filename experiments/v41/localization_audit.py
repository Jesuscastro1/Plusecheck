"""Independent synthetic stress test with paired injections and healthy controls."""

import csv
import hashlib
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from pulsecheck_dsp import personal
from scipy.signal import chirp, lfilter

from experiments.v4 import development as dev
from tools.research import v41_events as ev

SEED = 411290
SR = ev.SR


def fusion(x, ref):
    energy = ev.locate(x, ev.detect(x, ref))
    n = 1024
    power = ev.spectra(x, n)[2][1:-1] * n / (1.5 * ref)
    hits = (power.max(axis=0) > 25) | (power.mean(axis=0) > 2.5)
    step = n / (4 * SR)
    spans = ev.intervals(hits, step, 0)
    spectral = ev.locate(x, [(a + 2 * step, min(5, b + 2 * step)) for a, b in spans])
    return ev.locate(x, ev.fuse(energy, spectral))


def predict(x, base, ref):
    events = personal.analyze(base, x, mode="audit")["events"]
    return {
        "V4": [
            tuple(e[k] for k in ("start_s", "end_s", "low_hz", "high_hz", "peak_hz"))
            for e in events
        ],
        "fusion": fusion(x, ref),
    }


def challenge(background, duration, snr, kind, rng):
    size = round(SR * duration / 1000)
    offset = int(rng.integers(SR // 2, len(background) - size - SR // 2))
    t = np.arange(size) / SR
    freq = float(rng.uniform(480, 2400))
    if kind == "tone":
        y = np.sin(2 * np.pi * freq * t)
        lo, hi = freq - 100, freq + 100
    elif kind == "chirp":
        y = chirp(t, freq, size / SR, freq + 1100)
        lo, hi = freq, freq + 1100
    else:
        y = rng.normal(size=size)
        lo, hi = 0, SR / 2
    y *= np.hanning(size)
    x = background.copy()
    region = x[offset : offset + size]
    region += y * np.sqrt(np.mean(region**2) / np.mean(y**2)) * 10 ** (snr / 20)
    return x, [(offset / SR, (offset + size) / SR, lo, hi)]


def clean_summary(clips, base, ref):
    out = defaultdict(list)
    for x in clips:
        for name, events in predict(x, base, ref).items():
            out[name].append(sum(b - a for a, b, *_ in events) / 5)
    return {
        k: dict(
            clips=len(v),
            highlighted=int(sum(x > 0 for x in v)),
            mean_highlight_fraction=float(np.mean(v)),
        )
        for k, v in out.items()
    }


def real():
    with dev.FOLDS.open() as fp:
        rows = list(csv.DictReader(fp))
    out = {}
    for f in ("fan", "pump"):
        for u in ("id_00", "id_02", "id_04"):
            fold = [r for r in rows if r["machine_type"] == f and r["target"] == u]
            refs = {
                r["path"]: dev.load(r["path"])[: 5 * SR]
                for r in fold
                if r["role"] == "enroll" and r["draw"] == "0" and int(r["rank"]) < 5
            }
            paths = sorted(
                r["path"] for r in fold if r["role"] == "target_test" and r["label"] == "normal"
            )[:10]
            if set(refs) & set(paths) or len(refs) != 5 or len(paths) != 10:
                raise ValueError("unexpected overlap")
            base = personal.enroll(refs, mode="audit")
            if "center_db" not in base:
                out[f + "/" + u] = dict(blocked=base["state"])
                continue
            clips = [dev.load(p)[: 5 * SR] for p in paths]
            out[f + "/" + u] = clean_summary(
                clips, base, float(np.mean(np.square(list(refs.values()))))
            )
    return out


def main():
    start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    grouped = defaultdict(lambda: defaultdict(list))
    clean = {}
    for bg in ("white", "colored"):

        def make(kind=bg):
            x = rng.normal(size=SR * 5)
            if kind == "colored":
                x = lfilter([1], [1, -0.84], x)
            return (0.01 * x / np.sqrt(np.mean(x * x))).astype(np.float32)

        refs = {str(i): make() for i in range(5)}
        base = personal.enroll(refs, mode="audit")
        ref = float(np.mean(np.square(list(refs.values()))))
        clips = [make() for _ in range(6)]
        clean[bg] = clean_summary(clips, base, ref)
        for x in clips:
            for duration in (35, 180, 650):
                for db in (-6, 3, 12):
                    for kind in ("tone", "chirp", "burst"):
                        mix, truth = challenge(x, duration, db, kind, rng)
                        for method, events in predict(mix, base, ref).items():
                            trial = (1, len(events), ev.score(events, truth))
                            for key in ("all", bg, kind, f"{duration}ms", f"{db}dB"):
                                grouped[key][method].append(trial)
    data = dict(
        agent="09",
        seed=SEED,
        git_base=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sha256={
            Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in (__file__, ev.__file__, personal.__file__)
        },
        training="none",
        hypothesis="Frozen fusion improves V4 on independent injections",
        threshold="unchanged detector constants, temporal IoU >=0.5",
        enrollment="5 x 5s per background family",
        clean_controls=clean,
        results={k: {m: ev.aggregate(t) for m, t in g.items()} for k, g in grouped.items()},
        real_healthy=real(),
        runtime_s=time.perf_counter() - start,
        memory_mb=None,
        reproduction="uv run python -m experiments.v41.localization_audit",
        recommendation="Synthetic challenge only. Require independently labeled real events.",
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
