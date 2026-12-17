"""Raw-signal quality measurements. Never converts rejected audio into a fault score."""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from pulsecheck_dsp.normalize import Audio


@dataclass(frozen=True)
class QualityConfig:
    min_seconds: float = 5.0
    max_seconds: float = 15.0
    clipping_ratio_max: float = 0.001
    rms_dbfs_min: float = -55.0
    silence_ratio_max: float = 0.5
    noise_floor_dbfs: float = -60.0

    def __post_init__(self) -> None:
        values = tuple(asdict(self).values())
        if not all(np.isfinite(value) for value in values):
            raise ValueError("Quality settings must be finite")
        if not 0 < self.min_seconds <= self.max_seconds:
            raise ValueError("Invalid duration bounds")
        if not 0 <= self.clipping_ratio_max <= 1 or not 0 <= self.silence_ratio_max <= 1:
            raise ValueError("Quality ratios must be in [0, 1]")


@dataclass(frozen=True)
class QualityResult:
    passed: bool
    status: str
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    duration_s: float
    rms_dbfs: float | None
    clipping_ratio: float | None
    silence_ratio: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_quality(audio: Audio, sr: int, config: QualityConfig = QualityConfig()) -> QualityResult:
    if sr <= 0 or audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        return QualityResult(
            False, "recording_rejected", ("Invalid audio samples or rate",), (), 0, None, None, None
        )
    duration = audio.size / sr
    ac_audio = audio.astype(np.float64) - np.mean(audio, dtype=np.float64)
    rms_dbfs = float(20 * np.log10(max(float(np.sqrt(np.mean(ac_audio**2))), 1e-12)))
    clipped = float(np.mean(np.abs(audio) >= 0.999))
    frame_size = max(1, round(sr * 0.05))
    frames = np.array_split(ac_audio, max(1, int(np.ceil(audio.size / frame_size))))
    levels = np.array([np.sqrt(np.mean(frame.astype(np.float64) ** 2)) for frame in frames])
    silent = float(np.mean(levels < 10 ** (config.noise_floor_dbfs / 20)))
    reasons = []
    if duration < config.min_seconds:
        reasons.append(f"Too short: record at least {config.min_seconds:g} seconds")
    if duration > config.max_seconds:
        reasons.append("Too long: reduce recording duration")
    if clipped > config.clipping_ratio_max:
        reasons.append("Clipping: move the microphone farther away")
    if rms_dbfs < config.rms_dbfs_min:
        reasons.append("Too quiet: move closer to the machine")
    if silent > config.silence_ratio_max:
        reasons.append("Mostly silent: confirm that the machine is running")
    # Steady machine sound and steady ambient noise are not identifiable from one clip.
    warnings = (
        "Ambient SNR is unverified; keep background noise and microphone position consistent",
    )
    return QualityResult(
        not reasons,
        "accepted" if not reasons else "recording_rejected",
        tuple(reasons),
        warnings,
        duration,
        rms_dbfs,
        clipped,
        silent,
    )
