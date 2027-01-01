import numpy as np
import pytest

from experiments.v42.states import diverse, methods, weight


def test_reference_warning_does_not_discard():
    r = np.zeros((5, 12))
    r[-1] += 6
    w, review = weight(r)
    assert review.tolist() == [False] * 4 + [True]
    assert 0 < w[-1] < w[0] and np.isclose(w.sum(), 1)


def test_diversity_unique_and_bounded():
    x = np.zeros((15, 4))
    assert len(set(diverse(x, 15))) == 15
    with pytest.raises(ValueError):
        diverse(x, 16)


def test_unrelated_query_cannot_change_state_scores():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(213, 30))
    states = rng.normal(size=(213, 10))
    args = (np.arange(208, 213), rng.normal(size=(5, 5, 30)), rng.normal(size=(5, 5, 10)))
    before, _ = methods(x, states, *args)
    states[0] += 1e4
    x[0] += 1e4
    after, _ = methods(x, states, *args)
    for key in before:
        np.testing.assert_allclose(before[key][1:], after[key][1:])
