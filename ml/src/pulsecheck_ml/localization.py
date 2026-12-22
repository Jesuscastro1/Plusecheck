"""Shared CPU localization for standardized, unpadded recording coordinates."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.melspec import mel_centers

Array = NDArray[Any]
Reference = tuple[Array, Array]
Event = dict[str, float]


def merge_patches(values: Array, starts: Sequence[int], frames: int) -> Array:
    if (
        values.ndim != 3
        or not values.size
        or not np.isfinite(values).all()
        or len(starts) != len(values)
        or frames <= 0
    ):
        raise ValueError("Expected finite patches and one start per patch")
    total = np.zeros((values.shape[1], frames))
    count = np.zeros(frames)
    for patch, start in zip(values, starts, strict=True):
        if not 0 <= start < frames:
            raise ValueError("Patch starts outside recording")
        end = min(frames, start + patch.shape[1])
        total[:, start:end] += patch[:, : end - start]
        count[start:end] += 1
    if not count.all():
        raise ValueError("Missing recording frames")
    return np.asarray(total / count, dtype=np.float32)


def extract_residual_map(
    inputs: Array, outputs: Array, starts: Sequence[int], frames: int
) -> tuple[Array, Array]:
    if inputs.shape != outputs.shape:
        raise ValueError("Incompatible reconstruction")
    errors = np.square(inputs - outputs)
    residual = merge_patches(errors, starts, frames)
    scores = [p[:, : frames - s].mean() for p, s in zip(errors, starts, strict=True)]
    return residual, np.asarray(scores)


def fit_reference(maps: Sequence[Array]) -> Reference:
    """Fit only to disjoint healthy recordings, pooling frames within each Mel bin."""
    if not len(maps) or any(m.ndim != 2 or not m.size or not np.isfinite(m).all() for m in maps):
        raise ValueError("Invalid healthy residuals")
    x = np.concatenate(maps, axis=1).astype(np.float64)
    return x.mean(axis=1, keepdims=True), np.maximum(x.std(axis=1, keepdims=True), 1e-6)


def anomaly_heatmap(residual: Array, reference: Reference) -> Array:
    mean, scale = reference
    if (
        residual.ndim != 2
        or mean.shape != (len(residual), 1)
        or scale.shape != mean.shape
        or np.any(scale <= 0)
        or not all(np.isfinite(x).all() for x in (mean, scale, residual))
    ):
        raise ValueError("Invalid reference or residual")
    return np.asarray(np.maximum(0, (residual - mean) / scale), dtype=np.float32)


def score_recording(
    residual: Array, patch_errors: Array, reference: Reference | None = None
) -> dict[str, float]:
    ordered = np.sort(patch_errors)
    if (
        ordered.ndim != 1
        or not ordered.size
        or not np.isfinite(ordered).all()
        or residual.ndim != 2
        or len(residual) < 3
        or not residual.size
        or not np.isfinite(residual).all()
    ):
        raise ValueError("Invalid residual scores")
    mean = float(ordered.mean())
    top3 = float(ordered[-3:].mean())
    low, mid, high = np.array_split(residual, 3)
    scores = dict(
        mean=mean,
        max=float(ordered[-1]),
        top3=top3,
        top5=float(ordered[-5:].mean()),
        p95=float(np.percentile(ordered, 95)),
        band_low=float(low.mean()),
        band_mid=float(mid.mean()),
        band_high=float(high.mean()),
        combined=(mean + top3) / 2,
    )
    if reference is not None:
        scores["calibrated"] = float(anomaly_heatmap(residual, reference).mean())
    return scores


def events(
    heatmap: Array,
    config: FeatureConfig,
    duration: float,
    threshold: float = 6.0,
    gap_frames: int = 2,
) -> list[Event]:
    """Rank contiguous suprathreshold intervals by maximum positive z."""
    if (
        heatmap.ndim != 2
        or len(heatmap) != config.n_mels
        or not heatmap.size
        or not np.isfinite(heatmap).all()
        or not np.isfinite([duration, threshold]).all()
        or duration <= 0
        or threshold <= 0
        or gap_frames < 0
        or (heatmap.shape[1] - 1) * config.hop >= duration * config.sr
    ):
        raise ValueError("Invalid heatmap or event parameters")
    edges = mel_centers(config)
    active = np.flatnonzero(heatmap.max(axis=0) >= threshold)
    if not active.size:
        return []
    result = []
    for group in np.split(active, np.flatnonzero(np.diff(active) > gap_frames + 1) + 1):
        first = float(group[0] * config.hop / config.sr)
        last = min(duration, float((group[-1] * config.hop + config.n_fft) / config.sr))
        bins = heatmap[:, group].max(axis=1)
        peak = int(bins.argmax())
        left = right = peak
        while left and bins[left - 1] >= threshold:
            left -= 1
        while right + 1 < len(bins) and bins[right + 1] >= threshold:
            right += 1
        result.append(
            dict(
                start_seconds=first,
                end_seconds=last,
                duration_seconds=last - first,
                frequency_low_hz=float(edges[left]),
                frequency_high_hz=float(edges[right + 2]),
                peak_z=float(bins[peak]),
            )
        )
    return sorted(result, key=lambda e: -e["peak_z"])


KINDS = (
    "click",
    "impulses",
    "tone",
    "sweep",
    "harmonics",
    "burst",
    "rattle",
    "modulation",
    "nuisance",
)


def inject(audio: Array, sr: int, kind: str, seed: int, snr_db: float) -> tuple[Array, Event]:
    """Synthetic event with active-window background-to-event RMS ratio in dB."""
    if (
        audio.ndim != 1
        or sr < 8000
        or audio.size < sr // 4
        or not np.isfinite(audio).all()
        or kind not in KINDS
        or not -80 <= snr_db <= 80
    ):
        raise ValueError("Invalid fixture request")
    rng = np.random.default_rng(seed)
    seconds = rng.uniform(0.003, 0.012) if kind == "click" else rng.uniform(0.15, 2)
    n = min(len(audio), round(seconds * sr))
    start = int(rng.integers(len(audio) - n + 1))
    segment = audio[start : start + n].astype(np.float64)
    t = np.arange(n) / sr
    f = rng.uniform(250, min(2200, sr / 9))
    rate = rng.uniform(6, 23)
    low, high = 0.0, sr / 2
    signal = rng.normal(size=n)
    if kind in ("tone", "sweep", "harmonics", "nuisance"):
        f = 60 if kind == "nuisance" else f
        width = max(2 * sr / n, sr / 1024)
        low, high = f - width, f + width
        signal = np.sin(2 * np.pi * f * t)
        if kind == "sweep":
            signal = np.sin(2 * np.pi * f * (t + t * t * sr / (2 * n)))
            high = 2 * f + width
        elif kind == "harmonics":
            signal += 0.6 * np.sin(4 * np.pi * f * t) + 0.3 * np.sin(6 * np.pi * f * t)
            high = 3 * f + width
    elif kind in ("impulses", "rattle"):
        phase = (t * rate) % 1
        if kind == "impulses":
            signal *= np.exp(-phase * 40)
        else:
            signal *= np.exp(-phase * 7) * (np.sin(2 * np.pi * 3 * t) > -0.5)
    elif kind == "modulation":
        signal = segment * np.sin(2 * np.pi * rate * t)
    signal *= np.hanning(n)
    power = float(np.linalg.norm(signal))
    background = float(np.linalg.norm(segment))
    if min(power, background) <= 0:
        raise ValueError("Cannot define SNR on silence")
    mixed = audio.astype(np.float32, copy=True)
    mixed[start : start + n] += signal * (background / power * 10 ** (-snr_db / 20))
    truth = dict(
        start_seconds=start / sr,
        end_seconds=(start + n) / sr,
        frequency_low_hz=low,
        frequency_high_hz=high,
        seed=seed,
        snr_db=snr_db,
    )
    return mixed, truth


def _iou(a: Event, b: Event, start: str, end: str) -> float:
    union = max(a[end], b[end]) - min(a[start], b[start])
    overlap = min(a[end], b[end]) - max(a[start], b[start])
    return max(0.0, overlap) / union


def event_metrics(predictions: Sequence[Event], truth: Event | None, duration: float) -> Event:
    """One injected event per clip. Count at most one match at temporal IoU >= .5."""
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid duration")
    result: Event = dict(tp=0, fp=len(predictions), fn=int(truth is not None))
    if truth is not None:

        def temporal(event: Event) -> float:
            return _iou(event, truth, "start_seconds", "end_seconds")

        result.update(iou=0.0, frequency_iou=0.0, timestamp_error=duration)
        if predictions:
            best = max(predictions, key=temporal)
            iou = temporal(best)
            if iou > 0:
                result.update(
                    iou=iou,
                    frequency_iou=_iou(best, truth, "frequency_low_hz", "frequency_high_hz"),
                    timestamp_error=abs(best["start_seconds"] - truth["start_seconds"]),
                )
            if iou >= 0.5:
                result.update(tp=1, fp=len(predictions) - 1, fn=0)
    result["false_alarms_per_minute"] = result["fp"] * 60 / duration
    return result
