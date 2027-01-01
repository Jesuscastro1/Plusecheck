import numpy as np
import pytest

from experiments.v42.temporal import WIDTHS, frames, pool, screen, windows


def test_frame_layout():
    t = np.arange(160000) / 16000
    p = frames(np.sin(2 * np.pi * 1000 * t))
    assert p.shape == (80, 20)
    assert np.all(p.argmax(axis=1) == 2)
    assert [len(windows(p, w)) for w in WIDTHS] == [79, 39, 19, 9, 3, 1]
    with pytest.raises(ValueError):
        frames(t[:-1])


def test_bank_isolation():
    rng = np.random.default_rng(45)
    p = rng.random((7, 80, 20)).astype("float32")
    idx = np.array([[2, 3, 4, 5, 6]])
    baseline = screen(p, idx, 2)
    p[1] *= 100
    changed = screen(p, idx, 2)
    for k, v in changed.items():
        assert v[0, 0] == baseline[k][0, 0]
        assert v[0, 1] > baseline[k][0, 1]


def test_pooling():
    x = np.arange(20)[None, :]
    got = pool(x)
    assert got["top5"] == 19
    assert got["top10"] == 18.5
    assert got["persistence"] == 18
    assert got["mean"] <= got["lse"] <= got["maximum"]
