"""Validate the research runner on fixtures, without audio or GPU dependencies."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools/research"))
    import annotations
    import matrix
    import matrix_report

    return annotations, matrix, matrix_report


def test_matrix(modules):
    _, matrix, report = modules
    all_jobs = list(matrix.jobs())
    assert len(set(all_jobs)) == len(all_jobs) == 288
    assert len(set(map(matrix.location, all_jobs))) == 288
    assert sum(matrix.location(j).parent == matrix.ROOT for j in all_jobs) == 4
    values = {
        job: ({"auc": 0.6, "pauc": 0.55, "seconds": 1.0}, np.array([0.55, 0.65]))
        for job in all_jobs
    }
    summary = report.summarize(values)
    assert len(summary) == 16
    assert "All 288 fits finished" in report.final_report(values, summary)
    assert all(r["macro"] == pytest.approx(0.6) and r["delta"] == 0 for r in summary)
    assert report.summarize({}) == []


def test_review(modules):
    a, _, _ = modules

    def row(decision, *values):
        return dict(zip(a.FIELDS, ["test", decision, *values], strict=True))

    clean = row("none", "", "", "", "")
    unknown = row("uncertain", "", "", "", "")
    event = row("event", 0, 1, 80, 240)
    assert a.parse([clean], ["test"]) == {"test": []}
    assert a.parse([unknown], ["test"]) == {"test": None}
    for invalid in [
        [clean, event],
        [event, event],
        [row("event", 0, 11, 1, 2)],
        [row("event", 0, 1, 120, 15)],
        [row("pending", "", "", "", "")],
        [],
    ]:
        with pytest.raises(ValueError):
            a.parse(invalid, ["test"])
    boxes = a.parse([event], ["test"])["test"]
    assert a.match(boxes, boxes + boxes) == [(1, 1)]
    assert a.match(boxes, []) == []
    assert a.match(boxes, [[1, 2, 80, 240]]) == []
    assert a.match(boxes, [[0, 1, 230, 250]])[0][1] == pytest.approx(10 / 170)
