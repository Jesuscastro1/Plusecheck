"""Fixed gain and DC removal; never amplify a clip to its own peak."""

import numpy as np
from numpy.typing import NDArray

Audio = NDArray[np.float32]


def validate_audio(audio: Audio) -> None:
    if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("Audio must be a nonempty, finite mono waveform")


def normalize(audio: Audio, gain_db: float = 0.0) -> Audio:
    validate_audio(audio)
    if not np.isfinite(gain_db) or abs(gain_db) > 60:
        raise ValueError("Fixed gain must be finite and within +/-60 dB")
    centered = audio.astype(np.float64) - np.mean(audio, dtype=np.float64)
    return np.asarray(centered * 10 ** (gain_db / 20), dtype=np.float32)
