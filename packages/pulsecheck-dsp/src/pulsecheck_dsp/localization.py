"""Signed two-dimensional Mel events. Scores express deviation, not probability."""

from hashlib import sha256
from typing import Any

import numpy as np

from pulsecheck_dsp.config import DEFAULT_FEATURES as CFG
from pulsecheck_dsp.enhancement import enhance, segment
from pulsecheck_dsp.melspec import mel_centers
from pulsecheck_dsp.normalize import Audio, validate_audio

Record = dict[str, Any]
HZ = mel_centers(CFG)[1:-1]
EDGES = np.r_[CFG.fmin, (HZ[1:] + HZ[:-1]) / 2, CFG.fmax]
STEP = CFG.hop / CFG.sr
WINDOW = CFG.n_fft / CFG.sr


def events(
    z: Audio,
    delta: Audio,
    *,
    strong: float = 6.0,
    weak: float = 4.0,
    diagonal: bool = True,
    bridge: bool = True,
    adaptive: bool = False,
) -> list[Record]:
    """Grow strong seeds through weaker neighbours of the same sign."""
    if (
        z.ndim != 2
        or z.shape != delta.shape
        or z.shape[0] != len(HZ)
        or not np.isfinite(z).all()
        or not np.isfinite(delta).all()
        or np.any(z < 0)
        or not 0 < weak <= strong < np.inf
    ):
        raise ValueError("Invalid deviation maps or thresholds")
    if not z.size:
        return []
    hits: list[Record] = []
    adjacent = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diagonal:
        adjacent.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
    if bridge:
        adjacent.extend([(0, -2), (0, 2)])
    cutoff = np.full(len(HZ), strong)
    if adaptive:
        cutoff = np.maximum(cutoff, np.median(z, axis=1) + 4.0)
    for sign in (1, -1):
        active = (z >= weak) & (delta * sign > 0)
        for row, col in np.argwhere(active & (z >= cutoff[:, None])):
            if not active[row, col]:
                continue
            cells = [(int(row), int(col))]
            active[row, col] = False
            for b, t in cells:
                for db, dt in adjacent:
                    i, j = b + db, t + dt
                    if 0 <= i < len(HZ) and 0 <= j < active.shape[1] and active[i, j]:
                        if abs(dt) == 2 and delta[b, t + dt // 2] * sign < 0:
                            continue
                        active[i, j] = False
                        cells.append((i, j))
            bands, times = np.array(cells).T
            values = z[bands, times]
            peak = int(np.argmax(values))
            band, frame = cells[peak]
            frames = len(np.unique(times))
            width = len(np.unique(bands))
            if frames == 1 and width < 3 and values[peak] < 10:
                continue
            first, last = int(times.min()), int(times.max())
            start, end = first * STEP, (last * CFG.hop + CFG.n_fft) / CFG.sr
            low, high = float(EDGES[bands.min()]), float(EDGES[bands.max() + 1])
            kind = (
                "impulse"
                if frames <= 2 and width >= 5
                else "broadband"
                if width >= 12
                else "tonal"
                if width <= 3
                else "band"
            )
            hits.append(
                dict(
                    id=f"event-{first}-{band}-{frame}",
                    start_s=start,
                    end_s=end,
                    duration_s=end - start,
                    low_hz=low,
                    high_hz=high,
                    peak_hz=float(HZ[band]),
                    bandwidth_hz=high - low,
                    score=float(values[peak]),
                    peak_deviation=float(values[peak]),
                    mean_deviation=float(values.mean()),
                    integrated_evidence=float(values.sum()) * STEP,
                    change_db=float(delta[band, frame]),
                    persistence=frames / (last - first + 1),
                    repetition_s=None,
                    event_type=kind,
                    uncertainty=dict(
                        window_s=WINDOW,
                        hop_s=STEP,
                        peak_band_hz=float(EDGES[band + 1] - EDGES[band]),
                    ),
                    evidence="increased band power" if sign > 0 else "reduced band power",
                )
            )
    hits.sort(key=lambda h: (h["start_s"], h["peak_hz"]))
    groups: dict[tuple[float, bool], list[Record]] = {}
    for hit in hits:
        groups.setdefault((hit["peak_hz"], hit["change_db"] > 0), []).append(hit)
    for group in groups.values():
        if len(group) >= 4:
            intervals = np.diff([h["start_s"] for h in group])
            period = float(np.median(intervals))
            if period > 0 and np.max(abs(intervals - period)) <= max(STEP, 0.1 * period):
                for hit in group:
                    hit["repetition_s"] = period
    return hits


def preview(
    audio: Audio, result: Record, event_id: str, *, intensity: float = 1.0, context_s: float = 0.25
) -> Audio:
    """Listening aid for positive residuals. Never synthesize missing energy."""
    validate_audio(audio)
    if sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest() != result["sha256"]:
        raise ValueError("Analysis does not match recording")
    event = next((e for e in result["events"] if e["id"] == event_id), None)
    if event is None or not 0 <= intensity <= 1 or not 0 <= context_s < np.inf:
        raise ValueError("Unknown event or invalid options")
    a, b = event["start_s"], event["end_s"]
    if not intensity:
        return segment(audio, a, b, context_s, CFG.sr)
    if event["change_db"] <= 0:
        raise ValueError("Missing energy cannot be recovered. Compare the reference instead.")
    delta = np.asarray(result["maps"]["difference_db"], dtype=np.float32)
    if delta.ndim != 2 or delta.shape[0] != len(HZ) or not np.isfinite(delta).all():
        raise ValueError("Invalid residual map")
    times = np.arange(delta.shape[1]) * STEP + WINDOW / 2
    select = (HZ >= event["low_hz"]) & (HZ <= event["high_hz"])
    mask = np.where(select[:, None] & (times >= a) & (times < b), np.maximum(delta, 0.0), 0.0)
    if not mask.size or not mask.max():
        raise ValueError("No increased energy in the selected region")
    processed = enhance(audio, mask, CFG, strength=intensity)
    return segment(processed, a, b, context_s, CFG.sr)
