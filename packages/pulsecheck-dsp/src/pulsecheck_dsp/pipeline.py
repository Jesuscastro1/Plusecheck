"""Shared file-to-feature entry point. Consumers must apply raw quality checks first."""

from pathlib import Path

from pulsecheck_dsp.config import DEFAULT_FEATURES, FeatureConfig
from pulsecheck_dsp.io import load_wav
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import Audio, normalize
from pulsecheck_dsp.resample import to_target_sr


def features_from_wav(path: str | Path, config: FeatureConfig = DEFAULT_FEATURES) -> Audio:
    audio, sr = load_wav(path)
    return log_mel(normalize(to_target_sr(audio, sr, config.sr), config.gain_db), config)
