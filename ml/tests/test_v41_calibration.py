import numpy as np
import pytest

from experiments.v41.calibration import evaluate, history, thresholds


def test_no_target_information():
    x = np.arange(6 * 5 * 208).reshape(6, 5, 208).astype(float)
    y = np.tile(np.arange(208) < 100, (6, 1))
    before = thresholds(x, y, 1)
    x[1] = 1e7
    y[1] = ~y[1]
    assert thresholds(x, y, 1) == before
    with pytest.raises(ValueError):
        evaluate(x[:, :4], y)


def test_repeat_exceptions():
    assert all(history([0.2, 2.1])[1].values())
    assert not history([0.5, 1.1])[1]["repeat"]
    assert history([1.1, 0.5, 1.1])[2]["repeat"]
    assert not history([1.1, 0.5, 1.1])[2]["consecutive"]
