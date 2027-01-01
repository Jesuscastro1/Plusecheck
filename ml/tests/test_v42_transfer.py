import numpy as np
import pytest

from experiments.v42.audit_scores import check
from experiments.v42.evaluate import evaluate
from experiments.v42.gain import outer, score
from experiments.v42.transfer import fewshot, normalize, student


def test_gain_and_calibration_isolation():
    x = np.random.default_rng(42).normal(size=(213, 10))
    idx = np.arange(208, 213)
    clean = score(x, x, idx, 0, True)
    np.testing.assert_allclose(score(x, x, idx, 6, True), clean)
    assert np.mean(score(x, x, idx, -6, False)) > np.mean(score(x, x, idx, 0, False))
    base = np.zeros((6, 5, 208))
    for i, fold in enumerate(outer(base, base + 1)):
        np.testing.assert_array_equal(fold.sum(axis=(1, 2)), np.eye(6)[i] * 1040)


def test_support_order_and_query_isolation():
    x = np.random.default_rng(2).normal(size=(8, 10))
    v = normalize(x)
    np.testing.assert_allclose(fewshot(v[5:], v[:5]), fewshot(v[5:], v[:5][::-1]))
    np.testing.assert_allclose(student(x[:5], v[:5], x[5:])[0], student(x[:5], v[:5], x[5:6])[0])
    with pytest.raises(ValueError):
        normalize(np.zeros((2, 10)))


def test_tied_scores_and_corrupt_report():
    y = np.tile([0] * 108 + [1] * 100, (6, 1))
    cube = np.zeros((6, 5, 208))
    report = evaluate(y, cube)
    counts = check(cube, y, report)
    assert counts.shape == (6, 5, 4)
    report["macro"]["auc"] = 1
    with pytest.raises(AssertionError):
        check(cube, y, report)
