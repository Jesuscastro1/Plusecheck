"""Score orientation on a known clean reference, independent of learned quality."""

import numpy as np
import pytest
import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.melspec import log_mel, mel_filterbank
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.evaluation.metrics import binary_metrics
from pulsecheck_ml.localization import extract_residual_map, score_recording
from pulsecheck_ml.models.spatial import SpatialAE


@pytest.mark.parametrize(
    "bins,fft,fmin,minimum",
    [
        (64, 1024, 20, 3),
        (128, 1024, 20, 1),
        (128, 1024, 50, 1),
        (128, 1024, 100, 2),
        (128, 2048, 20, 3),
    ],
)
def test_filter_support(bins, fft, fmin, minimum):
    weights = mel_filterbank(FeatureConfig(n_mels=bins, n_fft=fft, fmin=fmin))
    support = (weights > 0).sum(axis=1)
    assert support.min() == minimum
    if minimum == 1:
        assert list(np.flatnonzero(support < 2)) == [2, 3]


@pytest.mark.parametrize(
    "bins,settings", [(64, dict(channels=(32, 64, 8), bottleneck=None, norm="none")), (128, {})]
)
@torch.inference_mode()
def test_added_broadband_noise_increases_reference_score(bins, settings):
    cfg = FeatureConfig(n_mels=bins)
    clean = (0.05 * np.sin(2 * np.pi * 440 * np.arange(20000) / cfg.sr)).astype("f")
    noisy = clean + np.random.default_rng(42).normal(0, 0.1, len(clean)).astype("f")
    reference = log_mel(clean, cfg)
    # A zero reconstruction after subtracting a known template isolates scoring sign.
    net = SpatialAE(**settings).eval()
    for p in net.parameters():
        p.zero_()
    scores = []
    for clip in (clean, noisy):
        features = log_mel(clip, cfg) - reference
        x, starts = patches(features)
        b = torch.from_numpy(x)[:, None]
        s = float(net.score_recording(b))
        assert s == pytest.approx(float((net(b) - b).square().mean()))
        residual, errors = extract_residual_map(x, net(b)[:, 0].numpy(), starts, features.shape[1])
        scores.append({"legacy": s, **score_recording(residual, errors)})
    for key in scores[0]:
        assert scores[1][key] > scores[0][key]
        assert binary_metrics([0, 1], [row[key] for row in scores])["roc_auc"] == 1
