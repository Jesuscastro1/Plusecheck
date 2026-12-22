"""Two-pass log-Mel extraction from replayable, target-rate mono PCM chunks."""

from collections.abc import Callable, Iterable, Iterator

import numpy as np

from pulsecheck_dsp.config import DEFAULT_FEATURES, FeatureConfig
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import Audio, validate_audio


def stream_log_mel(
    source: Callable[[], Iterable[Audio]], config: FeatureConfig = DEFAULT_FEATURES
) -> Iterator[Audio]:
    """Yield Mel-by-time blocks. Each call to source must replay identical samples.

    Supply disjoint nonempty chunks. Chunk boundaries may vary between passes.
    The first pass computes the recording-wide DC offset. The second carries
    unconsumed samples from the next frame start. A short recording gets one
    padded frame and longer recordings drop incomplete trailing frames.
    """
    total = 0.0
    length = 0
    for chunk in source():
        validate_audio(chunk)
        total += float(np.sum(chunk, dtype=np.float64))
        length += chunk.size
    if not length:
        raise ValueError("Empty audio source")
    dc = total / length
    gain = 10 ** (config.gain_db / 20)
    carry = np.empty(0, dtype=np.float32)
    seen = 0
    for chunk in source():
        validate_audio(chunk)
        seen += chunk.size
        if seen > length:
            raise ValueError("Source grew between passes")
        centered = ((chunk.astype(np.float64) - dc) * gain).astype(np.float32)
        block = np.concatenate((carry, centered))
        if block.size < config.n_fft:
            carry = block
            continue
        count = 1 + (block.size - config.n_fft) // config.hop
        carry = block[count * config.hop :].copy()
        yield log_mel(block, config)
    if seen != length:
        raise ValueError("Source shrank between passes")
    if length < config.n_fft:
        yield log_mel(carry, config)
