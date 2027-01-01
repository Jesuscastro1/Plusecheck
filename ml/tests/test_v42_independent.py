import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    return importlib.import_module("experiments.v42.independent")


@pytest.mark.parametrize(
    "case", ["silence", "constant", "clipping", "gain", "nan", "rate", "metadata"]
)
def test_invalid_audio(check, case):
    x = np.random.default_rng(42).normal(0, 0.02, 160000)
    if case in {"silence", "constant"}:
        x[:] = 0 if case == "silence" else 0.3
    elif case == "clipping":
        x[:500] = 1
    elif case == "gain":
        x *= 100
    elif case == "nan":
        x[123] = np.nan
    metadata = {} if case == "metadata" else dict(machine="fan/id_00", label="normal")
    with pytest.raises(ValueError):
        check.waveform(x, 8000 if case == "rate" else 16000, metadata)


def test_noise_is_not_evidence(check):
    x = np.random.default_rng(41).normal(0, 0.01, 160000)
    assert check.waveform(x, 16000, dict(machine="pump/id_04", label="normal")) is None
    with pytest.raises(ValueError):
        check.check_bank(["query"], list("abcde"), set())


@pytest.mark.parametrize("refs", ["aabcd", "abcdq", "abcdf", "abcd"])
def test_bank(check, refs):
    with pytest.raises(ValueError):
        check.check_bank(["q"], list(refs), list("abcde"))


@pytest.mark.parametrize("x", [np.ones((1, 768)), np.zeros((2, 768)), np.full((2, 768), np.nan)])
def test_bad_embeddings(check, x):
    with pytest.raises(ValueError):
        check.vectors(["a", "b"], x)


def test_duplicate_cache(check):
    with pytest.raises(ValueError):
        check.vectors(["a", "a"], np.ones((2, 768)))


@pytest.mark.parametrize("field", range(5))
def test_leakage(check, field):
    groups = [["fan/id_02"], ["fan/id_02"], ["pump/id_04"], ["a"], ["b"]]
    groups[field] = ["fan/id_00"] if field < 3 else groups[7 - field]
    with pytest.raises(ValueError):
        check.verify_fit("fan/id_00", *groups)


def test_ties_and_rejection(check):
    y = np.array([0, 0, 1, 1])
    x = np.array([0.0, 1.0, 0.0, 1.0])
    accepted = np.ones(4, bool)
    assert check.operating(x, y, 1.0, accepted) == dict(fpr=0.5, fnr=0.5, coverage=1.0)
    assert check.operating(x, y, 1.0, ~accepted) == dict(fpr=1.0, fnr=1.0, coverage=0.0)
    for s, labels, d in [
        (x, y, "lower"),
        (x, y + 1, "higher"),
        (x * np.nan, y, "higher"),
        (x[:0], y[:0], "higher"),
    ]:
        with pytest.raises(ValueError):
            check.operating(s, labels, 1.0, accepted, d)


def test_outer_labels_do_not_calibrate(check):
    y = np.tile([0, 1], (6, 104))
    scores = np.broadcast_to(y[:, None, :], (6, 5, 208)).copy()
    result = check.summary(scores, y)
    assert result["auc"] == 1 and result["fpr"] == 0 and result["fnr"] == 0
    y[0] = 1 - y[0]
    changed = check.summary(scores, y)
    assert result["units"]["fan/id_00"]["cut"] == changed["units"]["fan/id_00"]["cut"]
