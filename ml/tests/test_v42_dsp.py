import numpy as np

from experiments.v42.dsp import MEL, score


def test_mel_bank_covers_spectrum():
    assert MEL.shape == (128, 513)
    assert (MEL >= 0).all() and (MEL.sum(axis=1) > 0).all()


def test_score_uses_references_only():
    g = np.random.default_rng(0)
    x = g.normal(size=(220, 40))
    idx = np.arange(210, 215)
    a = score(x, slice(0, 208), idx)
    x2 = x.copy()
    x2[100] += 30  # change one query only
    b = score(x2, slice(0, 208), idx)
    for k in a:
        np.testing.assert_array_equal(np.delete(a[k], 100), np.delete(b[k], 100))
        assert b[k][100] > a[k][100]


def test_one_db_floor_limits_tiny_reference_spread():
    x = np.zeros((220, 10))
    x[0] = 2.0
    s = score(x, slice(0, 1), np.arange(210, 215))
    np.testing.assert_allclose(s["mean"], 2.0)
