import base64
import sqlite3
from unittest.mock import Mock

import numpy as np
from app.monitor import Monitor, wav
from app.retrieval import LocalIndex


def test_offline_index():
    encoder = Mock()
    encoder.encode.side_effect = lambda texts, **_: np.ones((len(texts), 768))
    store = Mock()
    index = store.get_or_create_collection.return_value
    index.count.side_effect = [0, 2, 0]
    index.query.return_value = {"ids": [["1", "0"]]}
    rank = LocalIndex(encoder, store, "test-revision")
    assert rank("rattle", ["a", "b"]) == [1, 0]
    assert index.upsert.call_args.kwargs["ids"] == ["0", "1"]
    rank("whine", ["a", "b"])
    index.upsert.assert_called_once()
    rank("whine", ["a", "c"])
    names = [c.kwargs["name"] for c in store.get_or_create_collection.call_args_list]
    assert names[0] == names[1] != names[2]
    assert encoder.encode.call_args.kwargs["normalize_embeddings"]
    assert rank("", ["a"]) == []


def test_semantic_failure_is_logged_and_does_not_block(caplog, monkeypatch, tmp_path):
    rng = np.random.default_rng(5)
    monitor = Monitor(sqlite3.connect(":memory:"))

    def call(path, **body):
        return monitor.handle("d" * 64, "POST", "machines" + path, body)

    def clip():
        return base64.b64encode(wav(rng.normal(0, 0.01, 80000).astype("f"))).decode()

    meta = dict.fromkeys(("manufacturer", "model", "mode", "device", "position"), "Sample")
    mid = call("", **meta, category="fan", condition="normal")["id"]
    call(f"/{mid}/enrollment", clips=[clip() for _ in range(5)])
    monkeypatch.setenv("PULSECHECK_CATALOG", "catalog.json")
    monkeypatch.setenv("PULSECHECK_MPNET", str(tmp_path / "missing"))
    monkeypatch.setattr("app.monitor.load_catalog", lambda _: ("passage",))
    monkeypatch.setattr("app.monitor.explain", lambda *_, **__: {"abstained": False})
    result = call(f"/{mid}/analyze", **meta, clip=clip())
    assert result["explanation"]["retrieval"] == "reviewed text (semantic ranking unavailable)"
    assert "FileNotFoundError" in caplog.text and "semantic" in caplog.text
