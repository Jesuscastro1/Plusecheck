"""Bounded WAV decoding with explicit channel selection."""

from pathlib import Path

import numpy as np
import soundfile as sf

from pulsecheck_dsp.normalize import Audio, validate_audio


def load_wav(path: str | Path, *, channel: int = 0, max_seconds: float = 15) -> tuple[Audio, int]:
    """Select channel zero by default, matching the DCASE MIMII microphone protocol."""
    with sf.SoundFile(str(path)) as source:
        if source.format not in {"WAV", "WAVEX"}:
            raise ValueError("Only WAV containers are supported")
        if not 0 <= channel < source.channels:
            raise ValueError("Requested channel does not exist")
        if (
            not np.isfinite(max_seconds)
            or max_seconds <= 0
            or source.frames > max_seconds * source.samplerate
        ):
            raise ValueError("WAV exceeds the configured duration limit")
        samples = source.read(dtype="float32", always_2d=True)
        sr = int(source.samplerate)
    audio = np.asarray(samples[:, channel], dtype=np.float32)
    validate_audio(audio)
    return audio, sr
