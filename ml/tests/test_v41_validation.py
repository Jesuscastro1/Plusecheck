import importlib
from pathlib import Path

import pytest


@pytest.fixture
def audit41(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    return importlib.import_module("experiments.v41.validation")


def sample(audit41):
    return [
        dict(
            machine=m,
            query=f"{m}/q{i}",
            label=i % 2,
            draw=d,
            refs=[f"{m}/r{j}" for j in range(5)],
            score=float(i % 2),
            rejected=False,
        )
        for m in audit41.UNITS
        for d in range(5)
        for i in range(4)
    ]


def test_equal(audit41):
    rows = sample(audit41)
    output = audit41.compare(rows, list(reversed(rows)))
    assert output["paired_delta"]["auc"]["ci95"] == [0, 0]
    assert output["candidate"]["macro"]["f1"] == 1


@pytest.mark.parametrize(
    "change",
    [
        dict(refs=["x"] * 5),
        dict(refs=list("abcde")),
        dict(label=1),
        dict(score=float("nan")),
        dict(machine="fan/id_06"),
        dict(draw=5),
    ],
)
def test_invalid(audit41, change):
    rows = sample(audit41)
    with pytest.raises(ValueError):
        audit41.compare(rows, [dict(rows[0], **change), *rows[1:]])


def test_coverage(audit41):
    rows = sample(audit41)
    for r in rows:
        if r["query"].endswith("q0"):
            r.update(rejected=True, score=None)
    report = audit41.evaluate(rows)
    assert report["macro"]["coverage_adjusted_accuracy"] == 0.75
    assert report["macro"]["accuracy"] == 1
