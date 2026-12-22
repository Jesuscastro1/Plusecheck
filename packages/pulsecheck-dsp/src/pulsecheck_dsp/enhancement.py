"""Listening aids operating exclusively on the original complex spectrum."""

import numpy as np

from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.melspec import mel_filterbank
from pulsecheck_dsp.normalize import Audio, validate_audio


def enhance(audio: Audio, heatmap: Audio, config: FeatureConfig, strength: float = 0.65) -> Audio:
    """Attenuate low-evidence cells using an unpadded Mel x frame residual map."""
    validate_audio(audio)
    n, hop = config.n_fft, config.hop
    count = max(1, 1 + (audio.size - n) // hop)
    if (
        heatmap.shape != (config.n_mels, count)
        or not np.isfinite(heatmap).all()
        or (heatmap < 0).any()
    ):
        raise ValueError("Expected finite nonnegative evidence for every real Mel frame")
    if not 0 <= strength <= 1 or hop > n // 2:
        raise ValueError("Require strength in [0, 1] and at least half overlap")
    # Extra windows complete the synthesis overlap at both boundaries.
    pad = ((n - 1) // hop) * hop
    padded = np.pad(audio.astype(np.float64), (pad, n))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n)[::hop]
    window = np.hanning(n + 1)[:-1]
    spectrum = np.fft.rfft(frames * window)
    peak = float(heatmap.max())
    if peak > float(heatmap.min()):
        bank = mel_filterbank(config).astype(np.float64)
        weights = bank / np.maximum(bank.sum(axis=0), 1e-15)
        mask = (heatmap.astype(np.float64).T / peak) @ weights
        for axis in (0, 1):
            a = np.moveaxis(mask, axis, 0)
            b = np.pad(a, ((1, 1), (0, 0)), mode="edge")
            a[:] = (b[:-2] + 2 * b[1:-1] + b[2:]) / 4
        start = pad // hop
        spectrum[start : start + count] *= 1 - 0.9 * strength * (1 - mask)
    output = np.zeros_like(padded)
    norm = np.zeros_like(padded)
    for i, frame in enumerate(np.fft.irfft(spectrum, n=n)):
        region = slice(i * hop, i * hop + n)
        output[region] += frame * window
        norm[region] += window**2
    keep = slice(pad, pad + audio.size)
    y = output[keep] / norm[keep]
    return np.asarray(y / max(1.0, float(np.abs(y).max())), dtype=np.float32)


def matched_pair(audio: Audio, enhanced: Audio) -> tuple[Audio, Audio]:
    """Attenuation-only RMS matching with shared peak headroom."""
    validate_audio(audio)
    validate_audio(enhanced)
    if audio.shape != enhanced.shape:
        raise ValueError("Playback lengths differ")
    pair = np.stack([audio, enhanced]).astype(np.float64)
    rms = np.sqrt(np.mean(pair**2, axis=1, keepdims=True))
    if rms.min() > 0:
        pair *= rms.min() / rms
    pair /= max(1.0, float(np.abs(pair).max()) / 0.98)
    return pair[0].astype(np.float32), pair[1].astype(np.float32)


def segment(
    audio: Audio, start_seconds: float, end_seconds: float, context: float = 0.25, sr: int = 16000
) -> Audio:
    """Copy the interval with context and five-millisecond cosine fades."""
    validate_audio(audio)
    if (
        sr <= 0
        or not 0 <= start_seconds < end_seconds <= len(audio) / sr
        or not 0 <= context < np.inf
    ):
        raise ValueError("Invalid segment")
    left = int(max(0.0, start_seconds - context) * sr)
    right = min(len(audio), int(np.ceil(min(len(audio) / sr, end_seconds + context) * sr)))
    clip = audio[left:right].copy()
    k = min(clip.size // 2, round(sr * 0.005))
    if k:
        fade = np.sin(np.linspace(0, np.pi / 2, k)) ** 2
        clip[:k] *= fade
        clip[-k:] *= fade[::-1]
    return clip


def gated_playback(
    original: Audio,
    enhanced: Audio,
    intervals: list[tuple[float, float]],
    sr: int = 16000,
    *,
    enabled: bool = False,
) -> Audio:
    """Opt in to processing inside confident detections, fading within each interval."""
    validate_audio(original)
    validate_audio(enhanced)
    if sr <= 0 or original.shape != enhanced.shape:
        raise ValueError("Incompatible tracks")
    if not enabled:
        return original.copy()
    mix = np.zeros_like(original)
    for start, end in intervals:
        if not 0 <= start < end <= original.size / sr:
            raise ValueError("Invalid detection")
        left, right = round(start * sr), round(end * sr)
        ramp = min((right - left) // 2, round(sr * 0.005))
        env = np.ones(right - left, dtype=np.float32)
        if ramp:
            env[:ramp] = np.sin(np.linspace(0, np.pi / 2, ramp)) ** 2
            env[-ramp:] = env[:ramp][::-1]
        mix[left:right] = np.maximum(mix[left:right], env)
    return np.asarray((1 - mix) * original + mix * enhanced, dtype=np.float32)
