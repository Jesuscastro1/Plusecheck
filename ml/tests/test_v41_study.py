import json

import numpy as np
import pytest

from experiments.v41.cache import vector
from experiments.v41.registry import HERE, records
from experiments.v41.study import adaptive, cutoff, dist


def test_registry():
    rows = list(records())
    assert len(rows) == 38
    assert rows == json.loads((HERE / "registry.json").read_text())
    assert len({r["id"] for r in rows}) == 38
    assert {r["id"] for r in rows if r["blocker"]} == {"V41-E025", "V41-E038"}
    assert all((HERE / r["artifact"]).is_file() for r in rows)


def test_shortened_waveform_and_gain():
    x = np.random.default_rng(11).normal(0, 0.01, 41413).astype("float32")
    a = vector(x)
    b = vector(x * 0.5)
    assert a["envelope"].shape == (256,)
    np.testing.assert_allclose(a["envelope"] - b["envelope"], 6.0206, atol=0.001)
    assert np.all(np.isfinite(a["sk"]))


def test_no_query_driven_stop_and_ties():
    ref = np.ones((5, 10))
    ref[-1] = 70
    assert adaptive(ref) == 3
    assert not dist(ref[:1], ref).any()
    ref[0] = 90
    assert adaptive(ref) == 5
    healthy = np.ones(100)
    assert not np.any(healthy >= cutoff(healthy, 0.05))
    with pytest.raises(ValueError):
        cutoff(healthy, 1)
