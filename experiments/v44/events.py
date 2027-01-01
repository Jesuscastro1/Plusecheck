"""CPU-only synthetic localization research. Run python -m experiments.v44.events."""

import json
from collections import Counter, defaultdict
from heapq import heappop, heappush

import numpy as np
from pulsecheck_dsp import personal
from pulsecheck_dsp.localization import CFG, EDGES, HZ, STEP, WINDOW, events
from pulsecheck_dsp.melspec import mel_filterbank
from threadpoolctl import threadpool_limits

from experiments.v43.localization import FIELDS, SR, challenge, match, summarize


def reference(refs):
    data = np.concatenate([personal._db(x) for x in refs], axis=1)
    center = np.median(data, axis=1, keepdims=True)
    mad = np.median(abs(data - center), axis=1, keepdims=True)
    return center, np.maximum(1.4826 * mad, personal.FLOOR_DB)


def boxes(hits):
    return [tuple(e[k] for k in FIELDS) for e in hits]


def diagnose(split):
    """Count injections with overlapping positive evidence at each frozen V4.3 stage."""
    counts = Counter()
    for refs, x, meta in challenge(split):
        if meta["category"] not in ("clicks", "impulse"):
            continue
        if not counts:
            center, scale = reference(refs)
        frames = np.lib.stride_tricks.sliding_window_view(x, CFG.n_fft)[:: CFG.hop]
        window = np.hanning(CFG.n_fft + 1)[:-1].astype("f")
        power = abs(np.fft.rfft(frames * window)) ** 2
        mel = mel_filterbank(CFG) @ power.T
        delta = personal._db(x) - center
        z = abs(delta) / scale
        hits = events(z, delta)
        t = np.arange(len(frames)) * STEP
        for a, b, *_ in meta["truth"]:
            use = (t < b) & (t + WINDOW > a)
            counts["truth"] += 1
            if not use.any():
                continue
            counts["frame"] += 1
            counts["fft_nonzero"] += int(power[use].max() > 0)
            counts["mel_nonzero"] += int(mel[:, use].max() > 0)
            counts["db_12"] += int(delta[:, use].max() >= 12)
            signed = (delta / scale)[:, use]
            counts["weak"] += int(signed.max() >= 4)
            counts["seed"] += int(signed.max() >= 6)
            active = (signed >= 6) & (((signed >= 4).sum(axis=0) >= 3) | (signed >= 10))
            counts["single_frame_candidate"] += int(active.any())
            overlap = [h for h in hits if h["start_s"] < b and h["end_s"] > a]
            counts["kept_positive"] += int(any(h["change_db"] > 0 for h in overlap))
            counts["time_iou_gate"] += int(
                any(
                    (min(b, h["end_s"]) - max(a, h["start_s"]))
                    / (max(b, h["end_s"]) - min(a, h["start_s"]))
                    >= 0.05
                    for h in overlap
                )
            )
        counts["matched"] += len(match(boxes(hits), meta["truth"]))
    return dict(counts)


# Freeze before evaluation: V4.3 match for historical boxes. Burst matching uses
# one-to-one absolute onset error <= 10 ms, with detections within 25 ms merged.
ONSET = 0.010
BURST_GAP = 0.025
HOP = 32


def channels(x, n):
    """Centered 2 ms grid including edges. FFT size equals Hann length."""
    if n not in (128, 256, 512) or x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite mono samples and a supported FFT size")
    pads = np.pad(x.astype(float), n // 2, mode="symmetric")
    frames = np.lib.stride_tricks.sliding_window_view(pads, n)[::HOP]
    mag = abs(np.fft.rfft(frames * np.hanning(n)))[:, 1:]
    diff = np.diff(mag, axis=0, prepend=mag[:1])
    power = mag**2
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak = abs(frames).max(axis=1)
    bands = power.reshape(len(mag), 8, -1).mean(axis=2)
    # Aggregate across bands to reject isolated tonal energy.
    return dict(
        flux=np.linalg.norm(diff, axis=1),
        positive=np.maximum(diff, 0).sum(axis=1),
        energy=rms,
        crest=peak / np.maximum(rms, 1e-8),
        peak=peak,
        slope=np.diff(rms, prepend=rms[:1]),
        multiband=np.sqrt(np.median(bands, axis=1)),
        high=np.sqrt(bands[:, 2:].mean(axis=1)),
        kurtosis=np.mean(power**2, axis=1) / np.maximum(np.mean(power, axis=1) ** 2, 1e-12),
    )


def bursts(trace, duration):
    """Recording-relative candidate detections. No labels or mechanical attribution."""
    center = np.median(trace)
    scale = max(1e-7, 1.4826 * np.median(abs(trace - center)), 0.02 * center)
    z = (trace - center) / scale
    above = np.flatnonzero(z >= 5)
    hits = []
    if not len(above):
        return hits
    for group in np.split(above, np.flatnonzero(np.diff(above) * HOP / SR > BURST_GAP) + 1):
        a = group[0] * HOP / SR
        b = min(duration, (group[-1] + 1) * HOP / SR)
        if b > a and b - a <= 0.12:
            hits.append(
                dict(
                    start_s=float(a),
                    end_s=float(b),
                    low_hz=0.0,
                    high_hz=8000.0,
                    peak_hz=None,
                    score=float(z[group].max()),
                    repetition_s=None,
                    event_type="transient",
                )
            )
    repeat(hits)
    return hits


def repeat(hits):
    """Group adjacent peak bins of the same sign around a fixed anchor."""
    groups = {}
    for hit in hits:
        peak = hit["peak_hz"]
        band = -2 if peak is None else int(np.argmin(abs(HZ - peak)))
        sign = hit.get("change_db", 1) > 0
        key = next((k for k in groups if k[1] == sign and abs(k[0] - band) <= 1), (band, sign))
        groups.setdefault(key, []).append(hit)
    for group in groups.values():
        if len(group) >= 4:
            gaps = np.diff([h["start_s"] for h in group])
            period = float(np.median(gaps))
            if period > 0 and max(abs(gaps - period)) <= max(STEP, 0.1 * period):
                for h in group:
                    h["repetition_s"] = period


def components(z, delta, method):
    """CC3 uses Hz-limited diagonals, CC4 marker flooding and CC5 ridge masks."""
    from scipy.ndimage import label, maximum_filter

    if method in (0, 1, 2):
        return events(z, delta, diagonal=method != 1, adaptive=method == 2)
    if method not in (3, 4, 5):
        raise ValueError("Unknown CC method")
    hits = []
    for sign in (1, -1):
        active = (z >= 4) & (delta * sign > 0)
        ridge = active & (z == maximum_filter(np.where(active, z, 0), size=(3, 1)))
        if method == 5:
            active = ridge
        seeds = active & (z >= 6)
        if method == 4:
            seeds &= ridge
        regions = defaultdict(list)
        queue = []
        if method == 4:
            labels, _ = label(seeds, structure=np.ones((3, 3)))
            for i, j in np.argwhere(seeds):
                heappush(queue, (-float(z[i, j]), int(i), int(j), int(labels[i, j])))
            grow(queue, regions, active, labels, z, method)
        else:
            labels = np.zeros_like(z, dtype=int)
            for key, (i, j) in enumerate(np.argwhere(seeds), 1):
                if active[i, j]:
                    queue.append((-float(z[i, j]), int(i), int(j), key))
                    grow(queue, regions, active, labels, z, method)
        for cells in regions.values():
            b, t = np.array(cells).T
            values = z[b, t]
            if t.min() == t.max() and len(cells) < 3 and max(values) < 10:
                continue
            peak, frame = cells[int(np.argmax(values))]
            area = np.diff(EDGES)[b] * STEP
            start = t.min() * STEP
            end = t.max() * STEP + WINDOW
            peaks = np.bincount(t, weights=ridge[b, t])
            hits.append(
                dict(
                    start_s=float(start),
                    end_s=float(end),
                    low_hz=float(EDGES[b.min()]),
                    high_hz=float(EDGES[b.max() + 1]),
                    peak_hz=float(HZ[peak]),
                    change_db=float(delta[peak, frame]),
                    repetition_s=None,
                    cells=len(cells),
                    area_s_hz=float(area.sum()),
                    peak=float(values.max()),
                    mean=float(values.mean()),
                    integrated_z_s_hz=float(values @ area),
                    score=float(np.average(values, weights=area)),
                    ambiguous=bool(peaks.max() > 1),
                )
            )
    hits.sort(key=lambda h: h["start_s"])
    repeat(hits)
    return hits


def grow(queue, regions, active, labels, z, method):
    while queue:
        cost, i, j, key = heappop(queue)
        if not active[i, j] or labels[i, j] not in (0, key):
            continue
        labels[i, j] = key
        active[i, j] = False
        regions[key].append((i, j))
        for b in range(max(0, i - 1), min(len(HZ), i + 2)):
            for t in range(max(0, j - 1), min(z.shape[1], j + 2)):
                if not active[b, t]:
                    continue
                if method == 3 and t != j and abs(HZ[b] - HZ[i]) > 100:
                    continue
                heappush(queue, (max(cost, -float(z[b, t])), b, t, key))


def onset_matches(pred, expected):
    """One-to-one matching with cardinality prior to timing error."""
    from scipy.optimize import linear_sum_assignment

    if not pred or not expected:
        return []
    gaps = abs(np.subtract.outer(pred, expected))
    reward = np.where(gaps <= ONSET + 1e-12, 1 + len(expected) - gaps / ONSET, 0)
    i, j = linear_sum_assignment(reward, maximize=True)
    return gaps[i, j][reward[i, j] > 0].tolist()


def synthetic():
    rng = np.random.default_rng(44017)
    t = np.arange(SR * 2) / SR
    for kind in (
        "click",
        "impulse",
        "repeated",
        "overlap",
        "low",
        "handling",
        "door",
        "clipping",
        "dropout",
        "interference",
        "control",
    ):
        for ms in (1, 5, 10, 20, 50):
            if kind == "click" and ms > 10 or kind == "impulse" and ms <= 10:
                continue
            for anchor in (0, 0.653, 2 - ms / 1000):
                noise = rng.uniform(0.004, 0.012)
                x = noise * rng.normal(size=len(t)) + 0.018 * np.sin(2 * np.pi * 612 * t)
                onsets = []
                if kind == "repeated":
                    onsets = [0.19, 0.433, 0.676, 0.919]
                elif kind in ("click", "impulse", "overlap", "low"):
                    onsets = [anchor]
                if kind == "overlap":
                    x += 0.018 * np.sin(2 * np.pi * 2750 * t) * (t >= 0.4) * (t < 1.3)
                for start in onsets:
                    a = round(start * SR)
                    x[a : a + 16 * ms] += (
                        rng.normal(size=16 * ms) * noise * (0.5 if kind == "low" else 4)
                    )
                mask = (t >= anchor) & (t < anchor + ms / 1000)
                if kind == "handling":
                    x[mask] += 0.15 * np.sin(2 * np.pi * 85 * t[mask])
                if kind in ("door", "interference"):
                    x[mask] += 0.04 * rng.normal(size=mask.sum())
                    if kind == "door":
                        x[mask] *= np.exp(-70 * (t[mask] - anchor))
                if kind == "clipping":
                    x[mask] = np.clip(100 * x[mask], -1, 1)
                if kind == "dropout":
                    x[mask] = 0
                yield kind, x, onsets


def screen():
    rows = defaultdict(list)
    for kind, x, truth in synthetic():
        for n in (128, 256, 512):
            for name, trace in channels(x, n).items():
                hits = bursts(trace, len(x) / SR)
                errors = onset_matches([h["start_s"] for h in hits], truth)
                repeated = any(h["repetition_s"] for h in hits)
                row = (len(hits), len(truth), errors, repeated == (kind == "repeated"))
                for category in ("overall", kind):
                    rows[f"{n}_{name}_{category}"].append(row)
    summary = {}
    for key, group in rows.items():
        pred, truth, errors, periodic = zip(*group, strict=True)
        tp = sum(map(len, errors))
        summary[key] = dict(
            n=len(group),
            tp=tp,
            fp=sum(pred) - tp,
            fn=sum(truth) - tp,
            onset_mae_ms=1000 * sum(map(sum, errors)) / tp if tp else None,
            repetition_accuracy=sum(periodic) / len(group),
        )
    return summary


def track_challenge():
    """Independent development probes. Direction and separation are assessed explicitly."""
    rng = np.random.default_rng(44018)
    t = np.arange(2 * SR) / SR
    carrier = 0.028 * np.sin(2 * np.pi * 886 * t)
    active = (t >= 0.311) & (t < 1.733)

    def base():
        return (carrier + 0.006 * rng.normal(size=t.size)).astype("f")

    center, scale = reference([base() for _ in range(5)])
    report = {}
    for kind in ("crossing", "gradual", "reduction", "boundary", "slow_drift"):
        rows = defaultdict(list)
        for i in range(8):
            x = base()
            mask = active if kind != "boundary" else t > 1.965
            seconds = t[mask]
            local = seconds - seconds[0]
            f = 2473 + 13 * i
            truth = [(seconds[0], seconds[-1] + 1 / SR, f - 50, f + 50, f)]
            if kind == "reduction":
                x[mask] -= carrier[mask]
                truth = [(0.311, 1.733, 836, 936, 886)]
            elif kind in ("crossing", "slow_drift"):
                slope = 613 if kind == "crossing" else 127
                signs = (1, -1) if kind == "crossing" else (1,)
                for sign in signs:
                    phase = f * local + sign * slope * (local - 0.711) ** 2 / 2
                    x[mask] += 0.04 * np.sin(2 * np.pi * phase)
                truth = [
                    (0.311, 1.733, f - slope * 0.711 - 50, f + slope * 0.711 + 50, None)
                ] * len(signs)
            else:
                gain = local / local.max() if kind == "gradual" else 1
                x[mask] += 0.04 * gain * np.sin(2 * np.pi * f * local)
            delta = personal._db(x) - center
            for k in range(6):
                hits = components(abs(delta) / scale, delta, k)
                eligible = [h for h in hits if (h["change_db"] < 0) == (kind == "reduction")]
                rows[k].append(
                    dict(
                        predicted=len(hits),
                        truth=truth,
                        matches=match(boxes(eligible), truth),
                        ambiguous=sum(h.get("ambiguous", False) for h in hits),
                    )
                )
        report[kind] = {
            f"CC{k}": dict(
                summarize(group),
                false_per_minute=30
                * sum(r["predicted"] - len(r["matches"]) for r in group)
                / len(group),
                ambiguous=sum(r["ambiguous"] for r in group) if k >= 3 else None,
            )
            for k, group in rows.items()
        }
    return report


def benchmark(split):

    rows = defaultdict(list)
    onset = Counter()
    measures = defaultdict(list)
    for index, (refs, x, meta) in enumerate(challenge(split)):
        if not index:
            center, scale = reference(refs)
        delta = personal._db(x) - center
        z = abs(delta) / scale
        variants = [components(z, delta, k) for k in range(6)]
        transients = bursts(channels(x, 128)["high"], len(x) / SR)
        variants.append(variants[0] + transients)
        if meta["category"] in ("clicks", "impulse"):
            truth = [q[0] for q in meta["truth"]]
            onset[meta["category"]] += len(onset_matches([h["start_s"] for h in transients], truth))
        for k, hits in enumerate(variants):
            # Full-band burst candidates have no peak. Keep them out of tonal matches.
            if k == 6 and meta["category"] not in ("clicks", "impulse"):
                matches = match(boxes(variants[0]), meta["truth"])
            else:
                matches = match(boxes(hits), meta["truth"])
            rows[k].append(dict(meta, predicted=len(hits), matches=matches))
            if k in (3, 4, 5):
                measures[k].extend(hits)
    report = {}
    for k, group in rows.items():
        summary = summarize(group)
        for category in ("clicks", "impulse", "sweep", "missing", "simultaneous"):
            summary[category] = summarize([r for r in group if r["category"] == category])["recall"]
        if measures[k]:
            summary["component_means"] = {
                key: float(np.mean([r[key] for r in measures[k]]))
                for key in (
                    "area_s_hz",
                    "cells",
                    "peak",
                    "mean",
                    "integrated_z_s_hz",
                    "score",
                    "ambiguous",
                )
            }
        report[f"CC{k}"] = summary
    return dict(components=report, onset_tp=dict(onset), diagnosis=diagnose(split))


if __name__ == "__main__":
    from pathlib import Path

    with threadpool_limits(limits=1):
        result = {
            "development": benchmark("development"),
            "evaluation": benchmark("evaluation"),
            "onset_screen": screen(),
            "tracks": track_challenge(),
        }
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
