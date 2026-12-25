import base64
import sqlite3
import time

import numpy as np
import pytest
from app.history import trend
from app.monitor import Monitor, decode, wav


def test_monitor():
    db = sqlite3.connect(":memory:")
    m = Monitor(db)
    token = "a" * 64

    def call(action, path="", **kw):
        return m.handle(token, action, "machines" + path, kw)

    with pytest.raises(PermissionError):
        m.handle("", "GET", "machines", {})
    meta = dict(
        manufacturer="Example",
        category="pump",
        model="Demo",
        mode="run",
        device="A",
        position="front",
        condition="suspect",
    )
    mid = call("POST", **meta)["id"]
    path = "/" + mid
    rng = np.random.default_rng(41)

    def clip(tone=False):
        x = rng.normal(0, 0.01, 80000).astype(np.float32)
        if tone:
            x[32000:48000] += 0.2 * np.sin(2 * np.pi * 3000 * np.arange(16000) / 16000)
        return base64.b64encode(wav(x)).decode()

    with pytest.raises(ValueError):
        decode("invalid!")
    with pytest.raises(ValueError):
        call("POST", path + "/analyze", **meta, clip=clip())
    clips = [clip() for _ in range(5)]
    with pytest.raises(ValueError):
        call("POST", path + "/enrollment", clips=clips, verified=True)
    assert call("POST", path + "/enrollment", clips=clips, verified=False)["state"] == "provisional"
    with pytest.raises(ValueError):
        call("POST", path + "/analyze", **dict(meta, mode="idle"), clip=clip())
    current = clip(True)
    a = call("POST", path + "/analyze", **meta, clip=current)
    with pytest.raises(ValueError, match="Already analyzed"):
        call("POST", path + "/analyze", **meta, clip=current)
    scan = "analyses/" + a["id"]
    assert a["events"] and a["baseline_state"] == "provisional"
    for kind in ("original", "enhanced", "reference", a["events"][0]["id"]):
        assert m.handle(token, "GET", scan + "/audio/" + kind, {}).startswith(b"RIFF")
    event = next(e for e in a["events"] if e["change_db"] > 0)
    assert a["evidence_state"] == "suspected_contaminated_reference"
    assert a["population_reference"] is None
    filtered = scan + "/audio/filter-75-" + event["id"]
    assert m.handle(token, "GET", filtered, {}).startswith(b"RIFF")
    with pytest.raises(ValueError):
        m.handle(token, "GET", scan + "/audio/filter-101-" + event["id"], {})
    for resource in ("machines" + path, scan, scan + "/audio/original"):
        with pytest.raises(LookupError):
            m.handle("b" * 64, "GET", resource, {})
    assert (
        call(
            "POST",
            path + "/enrollment",
            clips=[clip() for _ in range(5)],
            verified=True,
            repair="bearing replaced",
        )["version"]
        == 2
    )
    assert call("POST", path + "/analyze", **meta, clip=clip())["original_state"] == "provisional"
    assert len(call("GET", path + "/baseline")) == 2
    assert len(call("GET", path + "/history")) == 2
    with pytest.raises(ValueError):
        call("POST", path + "/rollback", version=1)
    assert call("POST", path + "/rollback", version=1, confirm=True)["state"] == "provisional"
    assert (
        call("POST", path + "/enrollment", clips=clips, verified=True, repair="reviewed")["version"]
        == 3
    )
    assert len(call("GET", path + "/baseline")) == 3
    call("DELETE", path)
    assert not call("GET")
    assert not db.execute("SELECT * FROM profiles").fetchall()
    assert not db.execute("SELECT * FROM scans").fetchall()
    call("POST", **meta)
    db.execute("UPDATE machines SET touched=?", (time.time() - 86400 * 31,))
    assert not call("GET")


def test_gradual_change():
    rows = [
        dict(original_score=x, events=[dict(low_hz=10, high_hz=25)])
        for x in [1] * 5 + [2, 3, 4, 5, 6]
    ]
    result = trend(rows)
    assert result["state"] == "increasing"
    assert result["possible_change_scan"] == 6
    rows.append(dict(original_score=1, events=[]))
    assert trend(rows)["state"] == "resolved in this scan"
