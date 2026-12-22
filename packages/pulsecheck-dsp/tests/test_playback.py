import numpy as np
import pytest
from pulsecheck_dsp.config import DEFAULT_FEATURES as cfg
from pulsecheck_dsp.enhancement import enhance, matched_pair
from pulsecheck_dsp.playback import healthy_power, peak_band, subtraction


def test_peak_band():
    h = np.zeros((64, 5), dtype="f")
    h[7, 2] = 5
    g = peak_band(h)
    assert (g[7] == 1).all() and (g[5] < g[6]).all() and np.allclose(g[10:], 0)
    assert (h != 0).sum() == 1
    assert not peak_band(np.ones_like(h)).any()


def test_artifacts():
    x = np.zeros(16000, dtype="f")
    ref = healthy_power([x], cfg)
    assert not enhance(x, subtraction(x, ref, cfg), cfg).any()
    x[8000] = 0.5
    g = subtraction(x, ref, cfg)
    assert g.min() >= 0 and g.max() <= 1
    for h in [g, peak_band(g)]:
        y = enhance(x, h, cfg)
        assert np.argmax(np.abs(y)) == 8000 and np.abs(y).max() <= 1
        assert not y[:6900].any() and not y[9100:].any()
        original, filtered = matched_pair(x, y)
        np.testing.assert_allclose(np.linalg.norm(original), np.linalg.norm(filtered), rtol=1e-6)
        np.testing.assert_allclose(enhance(x, h, cfg, 0), x, atol=1e-7)


def test_reference_errors():
    with pytest.raises(ValueError):
        healthy_power([], cfg)
    with pytest.raises(ValueError):
        subtraction(np.zeros(1), np.ones(64), cfg)
    with pytest.raises(ValueError):
        peak_band(np.ones((64, 5)), 0)
