import numpy as np
import pytest

from experiments.v42.distances import FLAGSHIP, methods, whiten


def test_woodbury_rank_deficient():
    rng = np.random.default_rng(42)
    u = rng.normal(size=(5, 64))
    u[1] = u[0]
    x = rng.normal(size=(8, 64))
    direct = np.linalg.solve(np.eye(64) + u.T @ u, x.T)
    expected = np.sqrt(np.sum(x * direct.T, axis=1) / 64)
    np.testing.assert_allclose(whiten(x, u), expected, rtol=1e-11)
    with pytest.raises(ValueError):
        whiten(x, u, 0)


def test_estimation_independent_of_queries():
    rng = np.random.default_rng(42)
    b = {
        "10_" + key: rng.normal(size=(213, p))
        for key, p in [("envelope", 32), ("welch", 20), ("state", 6)]
    }
    idx = np.arange(208, 213)
    centered = np.zeros((6, 5, 32))
    centered[0] = b["10_envelope"][idx] - b["10_envelope"][idx].mean(axis=0)
    a = methods(b, idx, centered, 0)
    assert len(a) == 20 and FLAGSHIP in a
    for v in b.values():
        v[0] += 100
    c = methods(b, idx, centered, 0)
    for key in a:
        assert np.isfinite(c[key]).all()
        np.testing.assert_allclose(a[key][1:], c[key][1:])
    np.testing.assert_allclose(a["D_shrink0"], a["D_euclidean"])
    assert np.all(a["W_first"] <= a["W_two"])
