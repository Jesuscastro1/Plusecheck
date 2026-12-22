"""Fixed patch slicing with one padded tail; callers split source files first."""

import numpy as np

from pulsecheck_dsp.normalize import Audio


def patches(features: Audio, frames: int = 32, hop: int = 16) -> tuple[Audio, list[int]]:
    if features.ndim != 2 or not features.shape[1] or not np.isfinite(features).all():
        raise ValueError("Features must be a finite, nonempty Mel x time matrix")
    if frames < 1 or not 1 <= hop <= frames:
        raise ValueError("Require 1 <= hop <= frames")
    length = features.shape[1]
    starts = list(range(0, max(1, length - frames + 1), hop))
    if starts[-1] + frames < length:
        starts.append(starts[-1] + hop)
    padded = np.pad(features, ((0, 0), (0, max(0, starts[-1] + frames - length))), mode="edge")
    return np.stack([padded[:, start : start + frames] for start in starts]), starts


def aligned_patches(features: Audio, frames: int = 32, hop: int = 16) -> tuple[Audio, list[int]]:
    """Anchor the last complete analysis window at the final valid frame."""
    windows, starts = patches(features, frames, hop)
    if features.shape[1] > frames and starts[-1] + frames > features.shape[1]:
        starts[-1] = features.shape[1] - frames
        windows[-1] = features[:, -frames:]
    return windows, starts
