import numpy as np
import pytest
from pydantic import ValidationError

from experiments.v42 import evaluate
from experiments.v43.compare import transfer
from experiments.v43.schema import Recording


def test_fold_isolation():
    rng = np.random.default_rng(43)
    y = np.tile([1] * 100 + [0] * 108, (6, 1))
    s = rng.normal(size=(6, 6, 5, 208))
    a = transfer(y, s)
    y[0] = np.roll(y[0], 20)
    np.testing.assert_array_equal(a[0], transfer(y, s)[0])
    s[0, 0] += 25
    np.testing.assert_allclose(transfer(y, s)[0, 0] - a[0, 0], 25)
    s[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        evaluate.validate(y, s)


def test_ties_and_polarity():
    y = np.array([0, 1])
    assert evaluate.ranking(y, np.ones((1, 2)))["auc"] == 0.5
    assert evaluate.decisions(y, np.array([[0, 1]]), 1)["confusion"] == [[1, 0], [0, 1]]
    assert evaluate.cutoff(np.ones(100), 0.05) > 1


def test_evidence():
    r = dict(
        schema_version="4.3",
        recording_id="a",
        machine_id="m",
        family="fan",
        verification="unknown",
        duration_s=2,
        sample_rate=16000,
    )
    assert Recording(**r).label is None
    event = dict(start_s=0, end_s=2, low_hz=0, high_hz=8000)
    Recording(**r, events=[event])
    for err in (
        dict(end_s=3),
        dict(high_hz=8001),
        dict(confirmed_cause="wear"),
        dict(start_s=float("nan")),
    ):
        with pytest.raises(ValidationError):
            Recording(**r, events=[event | err])
