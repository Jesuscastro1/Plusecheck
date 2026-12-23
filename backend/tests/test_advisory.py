import base64
import sqlite3

import numpy as np
import pytest
from app.monitor import Monitor, wav


def test_advisory_workflow():
    monitor = Monitor(sqlite3.connect(":memory:"))
    token = "b" * 64
    meta = dict(
        manufacturer="Test",
        model="Sample",
        category="pump",
        mode="run",
        device="A",
        position="left",
        condition="unknown",
        policy="v41_advisory",
    )
    mid = monitor.handle(token, "POST", "machines", meta)["id"]
    path = f"machines/{mid}/"

    def post(route, **kw):
        return monitor.handle(token, "POST", path + route, kw)

    rng = np.random.default_rng(11)

    def sound(gain):
        return base64.b64encode(wav(rng.normal(0, gain, 80000).astype("float32"))).decode()

    clips = [sound(0.02) for _ in range(5)]
    assert post("review", clips=clips[:1])["remaining"] == 4
    assert post("review", clips=clips[:3])["remaining"] == 2
    assert not monitor.handle(token, "GET", path + "baseline", {})
    with pytest.raises(ValueError):
        post("enrollment", clips=clips, verified=True)
    assert post("enrollment", clips=clips)["state"] == "provisional"
    assert monitor.handle(token, "GET", path + "reference", {}).startswith(b"RIFF")
    a = post("analyze", **meta, clip=sound(0.006))
    assert a["conditions"]["guidance"] and "maps" in a
    assert a["conditions"]["gain_db"] < -9
    assert a["acoustic_evidence"]["baseline_verified"] is False
    assert a["explanation"]["abstained"]
    with pytest.raises(ValueError, match="Unexpected microphone metadata"):
        post("analyze", **meta, clip=sound(0.02), capture_settings=[{"deviceId": "private"}])
    with pytest.raises(ValueError):
        post("analyze", **dict(meta, device="different"), clip=sound(0.02))
