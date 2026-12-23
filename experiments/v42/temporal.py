"""Temporal screening on frozen, healthy-only V4.2 banks. No learned weights."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from experiments.v4.development import load
from experiments.v41.localization_audit import challenge
from experiments.v42.common import ROOT, banks, dataset

WIDTHS = (2, 4, 8, 16, 40, 80)
SCALES = ("250ms", "500ms", "1s", "2s", "5s", "10s")
DRAW_COUNTS = (5, 30, 100)


def frames(x):
    if x.shape != (160000,) or not np.isfinite(x).all():
        raise ValueError("Expected 10 s at 16 kHz")
    # 8 Hz FFT bins. Discard DC and retain 20 bands of 50 bins each.
    z = np.fft.rfft(x.reshape(80, 2000) * np.hanning(2000))[:, 1:]
    return np.asarray((np.abs(z) ** 2).reshape(80, 20, 50).mean(axis=2), dtype=np.float32)


def windows(power, width):
    if width not in WIDTHS:
        raise ValueError("Invalid width")
    view = np.lib.stride_tricks.sliding_window_view(power, width, axis=-2)
    return (10 * np.log10(np.maximum(view[..., :: width // 2, :, :].mean(axis=-1), 1e-20))).astype(
        np.float32
    )


def pool(scores):
    n = scores.shape[-1]
    if n < 2:
        raise ValueError("Persistence needs two windows")
    sorted_scores = np.sort(scores, axis=-1)
    p = np.percentile(scores, [90, 95, 99], axis=-1)
    return dict(
        mean=scores.mean(axis=-1),
        maximum=sorted_scores[..., -1],
        median=np.median(scores, axis=-1),
        p90=p[0],
        p95=p[1],
        p99=p[2],
        lse=logsumexp(scores, axis=-1) - np.log(n),
        persistence=np.minimum(scores[..., 1:], scores[..., :-1]).max(axis=-1),
        **{
            f"top{k}": sorted_scores[..., -int(np.ceil(n * k / 100)) :].mean(axis=-1)
            for k in (5, 10, 20)
        },
    )


def screen(power, idx, nquery, save=None):
    results = {}
    multi = []
    for w, name in zip(WIDTHS, SCALES, strict=True):
        db = windows(power, w)
        healthy = np.median(np.median(db, axis=1)[idx], axis=1)
        if save is not None:
            save[name + "_template"] = healthy[:5]
        # Chunk by bank to bound transient memory on the 100-draw replay.
        batch = []
        for start in range(0, len(idx), 5):
            z = np.abs(db[None, :nquery] - healthy[start : start + 5, None, None, :]).mean(axis=-1)
            batch.append(z)
        z = np.concatenate(batch)
        if w == 4:
            out = pool(z)
            results.update({"time_500ms_" + k: v for k, v in out.items()})
            top = out["top10"]
        else:
            count = int(np.ceil(z.shape[-1] / 10))
            top = np.sort(z, axis=-1)[..., -count:].mean(axis=-1)
            results["time_" + name + "_top10"] = top
        multi.append(top)
    results["time_multiscale"] = np.mean(multi, axis=0)
    return results


def stress(power, b, i):
    rng = np.random.default_rng(8100 + i)
    idx = banks(b, 5)
    # Do not draw from enrollment pools. Paired perturbations only on known normals.
    eligible = np.flatnonzero(b["labels"] == 0)[:10]
    controls = np.stack([load(b["paths"][j]) for j in eligible])

    def evaluate(audio):
        x = np.concatenate([power, np.stack([frames(a) for a in audio])])
        return screen(np.concatenate([x[-10:], x[:-10]]), idx + 10, 10)

    original = evaluate(controls)
    trials = {}
    for kind, duration, db in [
        ("burst", 35, 3),
        ("burst", 650, 3),
        ("chirp", 180, 3),
        ("tone", 650, -6),
    ]:
        signals = [challenge(a, duration, db, kind, rng)[0] for a in controls]
        changed = evaluate(signals)
        trials[f"{kind}_{duration}_{db}"] = {
            k: float(np.mean(v - original[k])) for k, v in changed.items()
        }
    return trials


def main():
    start = perf_counter()
    data, _ = dataset()
    ROOT.mkdir(exist_ok=True, parents=True)
    paths = ROOT / "temporal_windows"
    paths.mkdir(exist_ok=True)
    results = {n: {} for n in DRAW_COUNTS}
    timings = []
    robustness = []
    for i, b in enumerate(data):
        t0 = perf_counter()
        power = np.stack([frames(load(path)) for path in b["paths"]])
        t1 = perf_counter()
        metadata = {
            "power": power,
            "paths": b["paths"],
            "start_s": np.arange(80) / 8,
            "band_center_hz": 204 + 400 * np.arange(20),
        }
        primary = banks(b, 5)
        secondary = banks(b, 100)
        assert np.array_equal(secondary[:30], banks(b, 30))
        scores = screen(power, np.concatenate([primary, secondary]), 208, metadata)
        t2 = perf_counter()
        np.savez(paths / f"unit_{i}.npz", **metadata)
        for n in DRAW_COUNTS:
            for k, v in scores.items():
                results[n].setdefault(k, []).append(v[:5] if n == 5 else v[5 : 5 + n])
        robustness.append(stress(power, b, i))
        timings.append(dict(extract_s=t1 - t0, replay_s=t2 - t1, files=len(power)))
        print(i, timings[-1], flush=True)
    for n, d in results.items():
        out = {k: np.stack(v) for k, v in d.items()}
        if any(v.shape != (6, n, 208) or not np.isfinite(v).all() for v in out.values()):
            raise ValueError("Invalid temporal result")
        np.savez(ROOT / f"temporal{n}.npz", **out)
    report = dict(
        agent=4,
        baseline="ce2ce9f",
        experiment_id="temporal",
        split="MIMII development id 00,02,04 only",
        seed="4100+d for secondary banks",
        hypothesis="Short windows reveal changes hidden by clip averages",
        enrollment="5 healthy references; original 5 and secondary 30,100 draws",
        training=None,
        features="20 linear bands; 125 ms FFT; 50 percent overlap across windows",
        metrics="recording scores for evaluation; paired synthetic stress score changes",
        runtime_s=perf_counter() - start,
        timing=timings,
        memory_bytes=None,
        artifact=".cache/v42/temporal{5,30,100}.npz",
        methods=sorted(results[5]),
        stress_mean_score_delta=robustness,
        limitations="No labeled real event times or independent microphones.",
        recommendation="Inspect false alarms on unmodified normals. No threshold tuning.",
        reproduce="python -m experiments.v42.temporal",
    )
    Path("experiments/v42/temporal.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
