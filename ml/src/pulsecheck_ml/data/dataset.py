"""Training-only normalization and bounded-cache patch datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.normalize import Audio
from pulsecheck_dsp.pipeline import features_from_wav
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.data.manifest import Recording, resolve_recording
from torch import Tensor
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Standardization:
    mean: Audio
    std: Audio

    def apply(self, features: Audio) -> Audio:
        return np.asarray((features - self.mean[:, None]) / self.std[:, None], dtype=np.float32)


def fit_standardization(
    rows: list[Recording], root: Path, config: FeatureConfig
) -> Standardization:
    if not rows or any(row.split != "train" or row.label != "normal" for row in rows):
        raise ValueError("Fit feature statistics only on training-normal recordings")
    total = np.zeros(config.n_mels, dtype=np.float64)
    square = np.zeros_like(total)
    count = 0
    for row in rows:
        features = features_from_wav(resolve_recording(root, row), config).astype(np.float64)
        total += features.sum(axis=1)
        square += (features**2).sum(axis=1)
        count += features.shape[1]
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean**2, 1e-6))
    return Standardization(mean.astype(np.float32), std.astype(np.float32))


class PatchDataset(Dataset[Tensor]):
    """All standardized patches computed once and held in memory (~0.15 MB per clip)."""

    def __init__(
        self, rows: list[Recording], root: Path, config: FeatureConfig, stats: Standardization
    ) -> None:
        self.rows, self.root, self.config, self.stats = rows, root, config, stats
        chunks = []
        for row in rows:
            features = features_from_wav(resolve_recording(root, row), config)
            values, _ = patches(stats.apply(features), config.patch_frames, config.patch_hop)
            chunks.append(values)
        self.values = torch.from_numpy(np.concatenate(chunks)).unsqueeze(1)

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def __getitem__(self, index: int) -> Tensor:
        return self.values[index]
