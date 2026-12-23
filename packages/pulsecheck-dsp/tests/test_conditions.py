import numpy as np
import pytest
from pulsecheck_dsp.conditions import compare, describe, review


def test_advisory_gain_preserves_delta():
    x = np.random.default_rng(1).normal(0, 0.02, 80000).astype("float32")
    a = describe(x)
    result = compare(a, describe(x * 0.5))
    assert result["gain_db"] == pytest.approx(-6.0206, abs=0.001)
    assert result["shape_db"] < 0.001
    assert result["raw_band_change_db"][0] < -6
    assert result["guidance"]
    assert review({"a": x})["remaining"] == 4
    assert review({"a": x, "b": x * 0.5})["state"] == "confirm recording position"


def test_transition_and_invalid():
    x = np.random.default_rng(2).normal(0, 0.02, 80000).astype("float32")
    x[:16000] = 0
    states = describe(x)
    assert states["snr_db"] is None and states["dropout_fraction"] == 0.2
    assert states["timeline"][1]["state"] == "level rise"
    assert review({"clip": np.ones_like(x)})["state"] == "poor recording quality"
    with pytest.raises(ValueError):
        describe(x[:100])
