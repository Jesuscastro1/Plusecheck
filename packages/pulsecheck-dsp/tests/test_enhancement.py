import numpy as np
import pytest
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.enhancement import enhance, matched_pair, segment
from pulsecheck_dsp.melspec import mel_centers


@pytest.mark.parametrize("size", [1, 400, 1024, 16001])
def test_roundtrip(size):
    x = np.random.default_rng(5).uniform(-1, 1, size).astype("float32")
    m = np.zeros((64, max(1, 1 + (size - 1024) // 512)), dtype="float32")
    np.testing.assert_allclose(enhance(x, m, FeatureConfig()), x, atol=1e-6)
    assert not enhance(x * 0, m, FeatureConfig()).any()


@pytest.mark.parametrize("bins", [64, 128])
def test_focus(bins):
    c = FeatureConfig(n_mels=bins)
    t = np.arange(16000) / 16000
    x = (0.45 * (np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 3000 * t))).astype("float32")
    orig = x.copy()
    m = np.zeros((bins, 30), "float32")
    m[np.abs(mel_centers(c)[1:-1] - 1000) < 150] = 1
    ratios = []
    for strength in [0, 0.65, 1]:
        y = enhance(x, m, c, strength)
        assert abs(y).max() <= 1
        z = np.abs(np.fft.rfft(y))
        ratios.append(20 * np.log10(z[1000] / z[3000]))
        a, b = matched_pair(x, y)
        np.testing.assert_allclose(np.mean(a * a), np.mean(b * b), rtol=1e-5)
        if strength == 0:
            np.testing.assert_allclose(x, y, atol=1e-6)
    print(bins, ratios)
    assert ratios[0] < 5 < ratios[1] < ratios[2]
    np.testing.assert_array_equal(orig, x)


def test_clip():
    x = np.ones(16000, "float32")
    clip = segment(x, 0.3, 0.5, 0.1)
    assert clip.size in (6400, 6401)
    assert clip[0] == clip[-1] == 0 and x.min() == 1
    with pytest.raises(ValueError):
        segment(x, 0.2, 0.1)
    for m in [np.zeros((64, 31)), np.full((64, 30), np.nan)]:
        with pytest.raises(ValueError):
            enhance(x, m, FeatureConfig())
