"""One deterministic high-quality resampling path."""

import numpy as np
import soxr

from pulsecheck_dsp.normalize import Audio, validate_audio


def to_target_sr(audio: Audio, original_sr: int, target_sr: int = 16000) -> Audio:
    validate_audio(audio)
    if original_sr <= 0 or target_sr <= 0:
        raise ValueError("Sample rates must be positive")
    if original_sr == target_sr:
        return audio.copy()
    return np.asarray(soxr.resample(audio, original_sr, target_sr, quality="HQ"), dtype=np.float32)
