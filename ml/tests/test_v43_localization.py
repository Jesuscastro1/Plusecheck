"""Regression checks independent of detector fitting."""

import numpy as np
import pytest

from experiments.v43.localization import SEEDS, challenge, geometry, match, summarize
from experiments.v43.localization.__main__ import auc
from experiments.v43.pooling import descriptors


def test_one_to_one_match_and_interval_geometry():
    a = (0, 2, 10, 30, 20)
    b = (1, 3, 20, 40, 30)
    assert len(match([a, a], [a])) == 1
    assert len(match([a], [a, a])) == 1
    assert len(match([a, b], [b, a])) == 2
    assert match([], []) == []
    assert match([a], [(2, 4, 10, 30, 20)]) == []
    overlap = geometry(a, b)
    assert overlap["time_iou"] == pytest.approx(1 / 3)
    assert overlap["frequency_iou"] == pytest.approx(1 / 3)
    assert overlap["tf_iou"] == pytest.approx(1 / 7)
    assert overlap["peak_mae_hz"] == 10
    result = summarize(
        [
            dict(truth=[a], matches=match([a, a], [a]), predicted=2),
            dict(truth=[], matches=[], predicted=1),
        ]
    )
    assert result["f1"] == 0.5
    assert result["controls_highlighted_pct"] == 100
    assert result["false_per_minute"] == 12
    assert auc([1, 1], [1, 1]) == 0.5


def test_generation_reproducibility_and_separation():
    assert SEEDS["development"] != SEEDS["evaluation"]
    a, x, m = next(challenge("development"))
    b, y, n = next(challenge("development"))
    c, z, o = next(challenge("evaluation"))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(x, y)
    assert m == n
    assert o["truth"] != m["truth"]
    assert not np.array_equal(a, c)
    assert not np.array_equal(x, z)


def test_frame_gain_and_resolution():
    # An exactly centered tone has DFT amplitude A*N/4 under a periodic Hann window.
    t = np.arange(80000) / 16000
    x = 0.25 * np.sin(2 * np.pi * 1000 * t) + np.random.default_rng(17).normal(size=len(t)) * 1.0e-7
    features = descriptors(x)
    raised = descriptors(2 * x)
    for fft in (256, 512, 1024, 2048):
        key = f"linear_{fft}"
        band = fft // 16
        assert features[key][:, 0].argmax() == band
        assert features[key][band, 0] == pytest.approx(20 * np.log10(fft / 16), abs=1.0e-5)
        assert raised[key][band, 0] - features[key][band, 0] == pytest.approx(6.0206, abs=1.0e-5)
