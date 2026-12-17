"""Aggregate Mel errors over fixed physical frequency bands."""

import numpy as np

from pulsecheck_dsp.config import DEFAULT_FEATURES, FeatureConfig
from pulsecheck_dsp.melspec import mel_centers
from pulsecheck_dsp.normalize import Audio

BANDS = {"low": (20.0, 500.0), "mid": (500.0, 2000.0), "high": (2000.0, 8000.0)}


def band_errors(error: Audio, config: FeatureConfig = DEFAULT_FEATURES) -> dict[str, float]:
    if error.ndim != 2 or error.shape[0] != config.n_mels or not np.isfinite(error).all():
        raise ValueError("Expected finite Mel x time errors")
    centers = mel_centers(config)[1:-1]
    result = {}
    for name, (low, high) in BANDS.items():
        mask = (centers >= low) & (centers < high)
        if mask.any():
            result[name] = float(np.mean(error[mask]))
    return result
