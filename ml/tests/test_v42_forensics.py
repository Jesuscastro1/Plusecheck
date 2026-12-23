import numpy as np

from experiments.v42.forensics import crossfit, diagnostic, evidence, metrics


def test_target_cannot_set_own_threshold():
    x = np.arange(3 * 5 * 40, dtype=float).reshape(3, 5, 40)
    y = np.tile([0] * 20 + [1] * 20, (3, 1))
    cut = crossfit(x, y)[1]
    x[1] += 10000
    y[1] = 1 - y[1]
    assert crossfit(x, y)[1] == cut


def test_ties_and_bank_switches():
    y = np.array([0] * 20 + [1, 1])
    scores = np.array([[0] * 18 + [1, 1, 1, 2], [0] * 18 + [1, 1, 1, 3]])
    assert diagnostic(y, scores)[:, -2:].tolist() == [[False, True], [False, True]]
    alerts = {k: scores >= 3 for k in ("M0", "M12", "fusion")}
    counts = evidence(y, scores, alerts)
    assert counts["missed"] == 3
    assert counts["bank_sensitive"] == 1
    assert counts["always_missed"] == 1
    assert counts["ranking_overlap"] == 2
    assert counts["transfer_compatible"] == 1
    stats = metrics(y, scores, alerts["M12"])
    assert stats["fn"] == 3 and stats["tp"] == 1 and stats["recall_5"] == 0.5
