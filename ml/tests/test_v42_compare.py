from experiments.v42.compare import GATES, gates


def test_gates_boundaries():
    m = dict(auc=0.920, worst_auc=0.820, fpr=0.0499, fnr=0.20, recall=0.80)
    assert all(gates(m).values())
    assert not gates(m | {"fpr": GATES["fpr"]})["fpr"]  # strictly below 5%
    assert not gates(m | {"auc": 0.9199})["auc"]
    assert not gates(m | {"fnr": 0.2001})["fnr"]
