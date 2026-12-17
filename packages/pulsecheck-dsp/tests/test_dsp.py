from pathlib import Path

import librosa
import numpy as np
import pytest
import soundfile as sf
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from pulsecheck_dsp.bands import band_errors
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import log_mel, mel_filterbank, torch_log_mel
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.quality import check_quality
from pulsecheck_dsp.resample import to_target_sr
from pulsecheck_dsp.windows import patches


@pytest.mark.parametrize("length", [1, 100, 1024, 16000, 44100])
def test_numpy_torch_and_librosa_parity(length: int) -> None:
    config = FeatureConfig()
    audio = np.random.default_rng(length).normal(0, 0.1, length).astype(np.float32)
    actual = log_mel(audio, config)
    twin = torch_log_mel(torch.from_numpy(audio), config).numpy()
    padded = np.pad(audio, (0, max(0, config.n_fft - length)))
    reference = np.log(
        librosa.feature.melspectrogram(
            y=padded,
            sr=config.sr,
            n_fft=config.n_fft,
            hop_length=config.hop,
            n_mels=config.n_mels,
            fmin=config.fmin,
            fmax=config.fmax,
            htk=True,
            norm="slaney",
            center=False,
            power=2.0,
        )
        + config.epsilon
    )
    np.testing.assert_allclose(actual, twin, atol=3e-5, rtol=1e-5)
    np.testing.assert_allclose(actual, reference, atol=3e-5, rtol=1e-5)


@settings(max_examples=30, deadline=None)
@given(
    st.lists(
        st.floats(min_value=-1, max_value=1, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=500,
    )
)
def test_normalization_stays_finite(values: list[float]) -> None:
    audio = np.asarray(values, dtype=np.float32)
    normalized = normalize(audio)
    assert np.isfinite(normalized).all()
    assert abs(float(normalized.mean())) < 1e-6


@settings(max_examples=40, deadline=None)
@given(st.integers(min_value=1, max_value=600))
def test_patch_coverage_and_geometry(length: int) -> None:
    features = np.ones((64, length), dtype=np.float32)
    values, starts = patches(features)
    assert values.shape == (len(starts), 64, 32)
    coverage = np.zeros(length, dtype=bool)
    for start in starts:
        coverage[start : start + 32] = True
    assert coverage.all()
    assert np.isfinite(values).all()


def test_no_per_clip_peak_normalization() -> None:
    audio = np.sin(np.arange(16000) * 0.1).astype(np.float32) * 0.1
    np.testing.assert_allclose(normalize(audio * 0.1), normalize(audio) * 0.1, atol=1e-8)


@pytest.mark.parametrize(
    "kind", ["silent", "quiet", "clipped", "short", "long", "nan", "empty", "dc"]
)
def test_bad_recordings_rejected_without_scores(kind: str) -> None:
    audio = (0.1 * np.sin(np.arange(80000) * 0.2)).astype(np.float32)
    if kind == "silent":
        audio[:] = 0
    elif kind == "quiet":
        audio *= 1e-5
    elif kind == "clipped":
        audio[:1000] = 1
    elif kind == "short":
        audio = audio[:100]
    elif kind == "long":
        audio = np.tile(audio, 4)
    elif kind == "nan":
        audio[0] = np.nan
    elif kind == "dc":
        audio[:] = 0.2
    else:
        audio = audio[:0]
    result = check_quality(audio, 16000)
    assert not result.passed
    assert result.status == "recording_rejected"
    assert result.reasons
    assert "score" not in result.to_dict()


def test_good_tone_passes_with_honest_snr_warning() -> None:
    audio = (0.1 * np.sin(np.arange(80000) * 0.2)).astype(np.float32)
    result = check_quality(audio, 16000)
    assert result.passed and result.warnings


def test_wav_channel_selection_and_resample(tmp_path: Path) -> None:
    audio = np.sin(np.arange(44100) * 2 * np.pi * 440 / 44100).astype(np.float32) * 0.1
    path = tmp_path / "stereo.wav"
    sf.write(path, np.column_stack([audio, -audio]), 44100, subtype="PCM_16")
    mono, sr = load_wav(path)
    assert sr == 44100
    assert np.max(mono) > 0.09  # Channel selection must not cancel opposite-phase channels.
    resampled = to_target_sr(mono, sr)
    assert len(resampled) == 16000
    dominant = np.fft.rfftfreq(len(resampled), 1 / 16000)[np.argmax(abs(np.fft.rfft(resampled)))]
    assert dominant == 440
    with pytest.raises(ValueError):
        load_wav(path, max_seconds=0.5)


def test_filterbank_and_bands() -> None:
    config = FeatureConfig()
    assert mel_filterbank(config).shape == (64, 513)
    assert band_errors(np.ones((64, 10), dtype=np.float32)) == {"low": 1, "mid": 1, "high": 1}
    with pytest.raises(ValueError):
        FeatureConfig(fmax=9000)
    assert config.fingerprint() != FeatureConfig(hop=256).fingerprint()
