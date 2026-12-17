"""Natural-log power Mel spectra; NumPy and optional Torch share all constants."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from pulsecheck_dsp.config import DEFAULT_FEATURES, FeatureConfig
from pulsecheck_dsp.normalize import Audio, validate_audio

if TYPE_CHECKING:
    from torch import Tensor


def mel_centers(config: FeatureConfig) -> NDArray[np.float64]:
    low, high = 2595 * np.log10(1 + np.array([config.fmin, config.fmax]) / 700)
    return np.asarray(700 * (10 ** (np.linspace(low, high, config.n_mels + 2) / 2595) - 1))


def mel_filterbank(config: FeatureConfig) -> NDArray[np.float32]:
    edges = mel_centers(config)
    frequencies = np.fft.rfftfreq(config.n_fft, 1 / config.sr)
    left = (frequencies[None, :] - edges[:-2, None]) / np.diff(edges)[:-1, None]
    right = (edges[2:, None] - frequencies[None, :]) / np.diff(edges)[1:, None]
    filters = np.maximum(0, np.minimum(left, right))
    filters *= (2 / (edges[2:] - edges[:-2]))[:, None]
    if np.any(filters.sum(axis=1) == 0):
        raise ValueError("Empty Mel filter: reduce n_mels or increase n_fft")
    return filters.astype(np.float32)


def log_mel(audio: Audio, config: FeatureConfig = DEFAULT_FEATURES) -> Audio:
    validate_audio(audio)
    if audio.size < config.n_fft:
        audio = np.pad(audio, (0, config.n_fft - audio.size))
    frames = np.lib.stride_tricks.sliding_window_view(audio, config.n_fft)[:: config.hop]
    window = np.hanning(config.n_fft + 1)[:-1].astype(np.float32)
    power = np.abs(np.fft.rfft(frames * window, axis=-1)) ** 2
    return np.asarray(np.log(mel_filterbank(config) @ power.T + config.epsilon), dtype=np.float32)


def torch_log_mel(audio: "Tensor", config: FeatureConfig = DEFAULT_FEATURES) -> "Tensor":
    """Reference/training twin; torch is imported only when explicitly requested."""
    import torch
    import torch.nn.functional as functional

    if audio.ndim != 1 or audio.numel() == 0 or not bool(torch.isfinite(audio).all()):
        raise ValueError("Audio must be a nonempty, finite mono waveform")
    if audio.numel() < config.n_fft:
        audio = functional.pad(audio, (0, config.n_fft - audio.numel()))
    window = torch.as_tensor(
        np.hanning(config.n_fft + 1)[:-1], dtype=audio.dtype, device=audio.device
    )
    spectrum = torch.stft(
        audio,
        n_fft=config.n_fft,
        hop_length=config.hop,
        window=window,
        center=False,
        return_complex=True,
    )
    filters = torch.as_tensor(mel_filterbank(config), dtype=audio.dtype, device=audio.device)
    return torch.log(filters @ spectrum.abs().square() + config.epsilon)
