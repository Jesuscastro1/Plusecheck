"""Deterministic synthetic challenge. Coordinates are seconds and Hz, not source positions."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import chirp
from scipy.special import logsumexp

SR = 16000
LENGTH = 5
SEEDS = {"development": 430119, "evaluation": 432937}
T = np.arange(SR * LENGTH) / SR
KINDS = (
    "tone",
    "simultaneous",
    "clicks",
    "impulse",
    "sweep",
    "am",
    "harmonic",
    "missing",
    "gradual",
    "healthy",
    "gain",
    "interference",
    "movement",
    "quiet",
)
FIELDS = ("start_s", "end_s", "low_hz", "high_hz", "peak_hz")


def background(rng, quiet=False):
    return (
        0.009 * rng.normal(size=T.size) + 0.019 * np.sin(2 * np.pi * 730 * T + rng.random() * 6)
    ) * (0.025 if quiet else 1)


def challenge(split):
    """Five independent references and disjoint nuisance, strength and event parameters."""
    dev = split == "development"
    rng = np.random.default_rng(SEEDS[split])
    refs = np.stack([background(rng) for _ in range(5)]).astype("f")
    for kind in KINDS:
        for d, duration in enumerate((0.045, 0.55) if dev else (0.075, 0.91)):
            for level in (-9, 8) if dev else (-6, 4):
                for trial in range(2):
                    x = background(rng, kind == "quiet")
                    y = x.copy()
                    freq = rng.uniform(950, 1580) if dev else rng.uniform(1660, 2300)
                    start = rng.uniform(0.3, 1.2) if dev else rng.uniform(1.3, 2.8)
                    if not trial:
                        start = 0 if not d else LENGTH - duration
                    if kind in ("clicks", "impulse"):
                        duration = (0.012, 0.028)[d] if dev else (0.009, 0.024)[d]
                    truth = []
                    if kind in ("movement", "interference", "gain", "healthy", "quiet"):
                        if kind == "movement":
                            y += (
                                0.06
                                * np.exp(-(((T - start) / 0.04) ** 2))
                                * np.sin(2 * np.pi * 80 * T)
                            )
                        if kind == "interference":
                            y += 0.015 * np.sin(2 * np.pi * (50 if dev else 60) * T)
                        if kind == "gain":
                            y *= 10 ** (level / 20)
                    else:
                        count = {"clicks": 4, "simultaneous": 2, "harmonic": 3}.get(kind, 1)
                        for j in range(count):
                            offset = j * (0.18 if dev else 0.28) if kind == "clicks" else 0
                            if kind == "simultaneous" and trial:
                                offset = j * duration / 3
                            a = min(round((start + offset) * SR), len(x) - round(duration * SR))
                            if kind == "clicks":
                                a = round((min(start, 3.0) + offset) * SR)
                            b = a + round(duration * SR)
                            t = np.arange(b - a) / SR
                            f = freq * (j + 1) if kind == "harmonic" else freq + j * 1800
                            if kind == "missing":
                                f = 730
                            signal = np.sin(2 * np.pi * f * t)
                            peak = f
                            lo, hi = f - 50, f + 50
                            if kind in ("impulse", "clicks"):
                                signal = rng.normal(size=len(t))
                                lo, hi, peak = 0, 8000, None
                            if kind == "sweep":
                                hi = f + (500 if dev else 820)
                                signal = chirp(t, f, duration, hi)
                                peak = None
                            if kind == "am":
                                signal *= 1 + 0.7 * np.cos(2 * np.pi * (11 if dev else 17) * t)
                            if kind == "gradual":
                                signal *= t / duration
                            taper = np.minimum(1, np.minimum(t, duration - t) / 0.004)
                            if kind == "missing":
                                noise = 0.009 * rng.normal(size=t.size)
                                y[a:b] += (noise - x[a:b]) * taper * (0.82 if level < 0 else 1)
                            else:
                                signal *= taper
                                signal *= 0.009 * 10 ** (level / 20) / np.sqrt(np.mean(signal**2))
                                y[a:b] += signal
                            truth.append((a / SR, b / SR, lo, hi, peak))
                    yield (
                        refs,
                        y.astype("f"),
                        dict(
                            category=kind,
                            duration="short" if not d else "long",
                            strength="weak" if level < 0 else "strong",
                            level=level,
                            trial=trial,
                            truth=truth,
                        ),
                    )


def geometry(p, q):
    a, b, f, g, h = p
    c, d, i, j, k = q
    time = max(0, min(b, d) - max(a, c))
    band = max(0, min(g, j) - max(f, i))
    area = time * band
    return dict(
        time_iou=time / (b - a + d - c - time),
        frequency_iou=band / (g - f + j - i - band),
        tf_iou=area / ((b - a) * (g - f) + (d - c) * (j - i) - area),
        onset_mae_s=abs(a - c),
        offset_mae_s=abs(b - d),
        peak_mae_hz=None if k is None else abs(h - k),
    )


def match(pred, truth):
    if not pred or not truth:
        return []
    table = [[geometry(p, q) for q in truth] for p in pred]
    # Maximize match count first and then total rectangular IoU.
    reward = np.array(
        [
            [
                1 + len(truth) + m["tf_iou"]
                if m["time_iou"] >= 0.05 and m["frequency_iou"] >= 0.05
                else 0
                for m in row
            ]
            for row in table
        ]
    )
    rows, cols = linear_sum_assignment(reward, maximize=True)
    return [table[i][j] for i, j in zip(rows, cols, strict=True) if reward[i, j] > 0]


def summarize(rows):
    hits = [m for row in rows for m in row["matches"]]
    tp = len(hits)
    predicted = sum(row["predicted"] for row in rows)
    expected = sum(len(row["truth"]) for row in rows)
    controls = [row for row in rows if not row["truth"]]

    def average(name):
        values = [m[name] for m in hits if m[name] is not None]
        return round(sum(values) / len(values), 5) if values else None

    def ratio(a, b):
        return round(a / b, 5) if b else None

    return dict(
        n=len(rows),
        tp=tp,
        fp=predicted - tp,
        fn=expected - tp,
        precision=ratio(tp, predicted),
        recall=ratio(tp, expected),
        f1=ratio(2 * tp, predicted + expected),
        false_per_minute=ratio(60 * (predicted - tp), len(rows) * LENGTH),
        control_false_per_minute=ratio(
            60 * sum(r["predicted"] for r in controls), len(controls) * LENGTH
        ),
        controls_highlighted_pct=ratio(
            100 * sum(r["predicted"] > 0 for r in controls), len(controls)
        ),
        **{
            key: average(key)
            for key in (
                "time_iou",
                "frequency_iou",
                "tf_iou",
                "onset_mae_s",
                "offset_mae_s",
                "peak_mae_hz",
            )
        },
    )


def pools(z, delta, hits):
    scores = {}
    ordered = np.sort(z.ravel())[::-1]
    for portion in (0.1, 0.5, 1, 2, 5, 10):
        scores[f"top_{portion}pct"] = float(ordered[: int(np.ceil(z.size * portion / 100))].mean())
    scores["temporal_top3"] = float(np.sort(z.max(axis=0))[-3:].mean())
    scores["log_mean_exp"] = float(logsumexp(z) - np.log(z.size))
    scores["integrated"] = max((e["integrated_evidence"] for e in hits), default=0.0)
    scores["duration"] = sum(e["duration_s"] * e["score"] for e in hits)
    scores["repetition"] = sum(e["score"] for e in hits if e["repetition_s"])
    for sign, name in ((1, "positive"), (-1, "negative")):
        scores[name] = float(np.max(np.where(delta * sign > 0, z, 0.0)))
    return scores
