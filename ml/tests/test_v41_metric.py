import numpy as np
import pytest

from tools.research.v41_metric import compare, fit_metric, safe_bank


def test_excludes_query_and_nonhealthy_references():
    rows = [dict(path=str(i), rank=i, role="enroll", draw=0, label="normal") for i in range(5)]
    assert safe_bank(rows, 0, {"query"}) == list("01234")
    with pytest.raises(ValueError):
        safe_bank(rows, 0, {"2"})
    rows[1]["label"] = "abnormal"
    with pytest.raises(ValueError):
        safe_bank(rows, 0, set())


def test_source_metric_ignores_between_machine_shift():
    x = np.array([[1, 1], [2, 1], [4, 1], [6, 1], [5, 1]], dtype=float)
    w = fit_metric([x, x + 500])
    assert np.allclose(w, fit_metric([x]))
    assert w[1] > w[0] > 0
    scores = compare(np.array([[2, 1], [40, 40]], dtype=float), x, w)
    assert all(np.isfinite(v).all() for v in scores.values())
    assert scores["knn1"][0] < 1e-8
    assert scores["source_metric"][1] > scores["source_metric"][0]
