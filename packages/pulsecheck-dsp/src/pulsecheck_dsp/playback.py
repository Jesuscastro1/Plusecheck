"""Alternative listening masks, synthesized by pulsecheck_dsp.enhancement.enhance."""

from collections.abc import Sequence

import numpy as np

from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import Audio, normalize


def peak_band(heatmap: Audio, half_width: int = 2) -> Audio:
    """Smooth static soft bandpass centered on the strongest Mel cell."""
    if (
        heatmap.ndim != 2
        or not heatmap.size
        or not np.isfinite(heatmap).all()
        or np.any(heatmap < 0)
        or not isinstance(half_width, int)
        or half_width < 1
    ):
        raise ValueError("Expected nonnegative evidence and a positive integer half width")
    if heatmap.min() == heatmap.max():
        return np.zeros_like(heatmap)
    peak = int(heatmap.max(axis=1).argmax())
    distance = np.abs(np.arange(len(heatmap)) - peak) / (half_width + 1)
    profile = np.cos(0.5 * np.pi * distance.clip(0, 1)) ** 2
    return np.broadcast_to(profile[:, None], heatmap.shape).astype(np.float32)


def healthy_power(clips: Sequence[Audio], cfg: FeatureConfig) -> Audio:
    """Median Mel power across healthy reference frames."""
    if not clips:
        raise ValueError("Missing reference audio")
    values = [log_mel(normalize(x), cfg) for x in clips]
    median = np.median(np.concatenate(values, axis=1), axis=1, keepdims=True)
    return np.asarray(np.exp(median), dtype=np.float32)


def subtraction(audio: Audio, reference: Audio, cfg: FeatureConfig) -> Audio:
    """Magnitude retention from nonnegative power subtraction in Mel coordinates."""
    if (
        reference.shape != (cfg.n_mels, 1)
        or not np.isfinite(reference).all()
        or (reference < 0).any()
    ):
        raise ValueError("Expected one nonnegative healthy power per Mel band")
    power = np.exp(log_mel(normalize(audio), cfg))
    return np.asarray(np.sqrt(np.maximum(0, 1 - reference / power)), dtype=np.float32)
