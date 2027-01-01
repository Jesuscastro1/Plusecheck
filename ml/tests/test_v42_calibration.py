import numpy as np

from experiments.v42.calibration import normalize, score, self_scores


def _data(seed=0):
    g = np.random.default_rng(seed)
    return g.normal(size=(220, 8)), g.normal(size=(220, 6)), np.arange(210, 215)


def test_self_scores_ignore_queries():
    e, w, idx = _data()
    a = self_scores(e, w, idx)
    e2, w2 = e.copy(), w.copy()
    e2[:208] += 50
    w2[:208] -= 50
    b = self_scores(e2, w2, idx)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_normalization_is_monotonic_per_draw():
    e, w, idx = _data(1)
    q = score(e, w, slice(0, 208), idx)["M12"]
    r = self_scores(e, w, idx)["M12"]
    for v in normalize(q, r).values():
        assert np.array_equal(np.argsort(q, kind="stable"), np.argsort(v, kind="stable"))
