"""Check paired AUC calculations on tiny data without loading development artifacts."""

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def test_paired_bootstrap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools/research"))
    import compare21 as c

    y = np.array([1, 0, 0, 1, 0])
    scores = np.array([0.3, 0.1, 0.3, 0.9, 0.8])
    table = c.ranks(y, scores)
    np.testing.assert_allclose(table.mean(), roc_auc_score(y, scores))
    draws = c.weights(y, 42)
    samples = c.bootstrap(table, draws)
    for index in range(10):
        counts = np.zeros(len(y))
        counts[y == 1] = draws[0][index]
        counts[y == 0] = draws[1][index]
        np.testing.assert_allclose(samples[index], roc_auc_score(y, scores, sample_weight=counts))
    ref = c.bootstrap(c.ranks(y, -scores), draws)
    np.testing.assert_allclose(samples + ref, 1)
    cell = (table.mean(), 0.5, samples)
    data = {
        ("corrected", k, "mean"): {(m, t, s): cell for m, t in c.UNITS for s in c.SEEDS}
        for k in c.KEYS
    }
    pairs = list(c.contrasts(data))
    assert all(
        p["delta"] == 0 and p["low"] == p["high"] == 0 for p in pairs if p["method"] == "mean"
    )
    data["corrected", "DN1", "mean"].popitem()
    assert all(p["delta"] == "" for p in c.contrasts(data) if p["model"] == "DN1")
