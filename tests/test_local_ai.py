from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest
from filelock import FileLock, Timeout

from local_ai import __main__ as queue
from local_ai import runtime


def test_admission():
    resources = {"ram_free": 4096, "vram_free": 800}
    assert queue.ready("fft", resources, 2, True)
    assert not queue.ready("fft", resources, 3, False)
    assert not queue.ready("train", resources, 0, True)
    assert not queue.ready("train", resources, 1, False)
    assert not queue.ready("dsp", resources, 0, True)
    assert not queue.ready("dsp", dict(resources, ram_free=900), 0, False)
    assert not queue.ready("fft", dict(resources, ram_free=900), 0, False)
    assert len(set(runtime.ROLES)) == 12


def test_recovery(tmp_path, monkeypatch):
    db = queue.connect(tmp_path / "jobs")
    db.executemany(
        "INSERT INTO jobs(kind,value,status,attempts) VALUES (?,?,'running',?)",
        [("fft", "7", 1), ("bad", "", 1), ("fft", "3", 3)],
    )
    monkeypatch.setattr(queue, "memory", lambda: dict(ram_free=5000, vram_free=5000))
    queue.serve(db, True)
    assert db.execute("SELECT status,attempts FROM jobs ORDER BY id").fetchall() == [
        ("done", 2),
        ("failed", 2),
        ("failed", 3),
    ]
    db.close()


def test_inference_retry(monkeypatch):
    api = Mock(
        side_effect=[
            RuntimeError("CUDA out of memory"),
            RuntimeError("missing"),
            {"response": "ok"},
        ]
    )
    monkeypatch.setattr(runtime, "api", api)
    monkeypatch.setattr(runtime, "unload", Mock())
    assert runtime.infer("dsp", "test")["response"] == "ok"
    calls = [c.args[1] for c in api.call_args_list]
    assert [c["options"]["num_ctx"] for c in calls] == [8192, 4096, 8192]
    assert calls[-1]["model"] == "qwen3:4b"


def test_gpu_guard(monkeypatch):
    stop = Mock()
    monkeypatch.setattr(runtime.subprocess, "run", stop)
    monkeypatch.setattr(
        runtime, "api", Mock(return_value={"models": [{"name": "pulsecheck-ai:latest"}]})
    )
    with pytest.raises(RuntimeError):
        runtime.unload()
    assert stop.call_args.args[0] == ["ollama", "stop", "pulsecheck-ai"]


def test_worker_lock(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(queue, "STATE", tmp_path)
    monkeypatch.setattr(queue.sys, "argv", ["local_ai", "drain"])
    with FileLock(tmp_path / "worker.lock"), pytest.raises(Timeout):
        queue.main()


def test_training_batch_recovery(tmp_path, monkeypatch):
    import torch
    from pulsecheck_ml.training import train

    calls = []
    monkeypatch.setattr(queue, "unload", lambda: calls.append("stop"))
    monkeypatch.setattr(queue, "memory", lambda: dict(vram_free=4000))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def simulate(config, machine):
        calls.append(config.batch_size)
        if config.batch_size == 32:
            raise RuntimeError("CUDA out of memory")
        return config.output

    monkeypatch.setattr(train, "run_training", simulate)
    assert queue.training("fan", tmp_path) == str(tmp_path / "16")
    assert calls == ["stop", 32, 16]


@pytest.mark.parametrize("error", [RuntimeError("other model resident"), KeyError("models")])
def test_fallback_runs_when_unload_fails(monkeypatch, error):
    replies = [RuntimeError("missing model"), {"response": "ok"}]
    monkeypatch.setattr(runtime, "api", Mock(side_effect=replies))
    monkeypatch.setattr(runtime, "unload", Mock(side_effect=error))
    result = runtime.infer("dsp", "test")
    assert result["response"] == "ok"
    assert result["retries"] == ["missing model", f"Unload failed: {error!r}"]


def test_interrupt_saves_the_running_job(tmp_path, monkeypatch):
    db = queue.connect(tmp_path / "jobs")
    db.execute("INSERT INTO jobs(kind,value) VALUES ('fft','7')")
    release = Event()
    monkeypatch.setattr(queue, "memory", lambda: dict(ram_free=5000, vram_free=5000))
    monkeypatch.setattr(queue, "execute", lambda *_: release.wait(5) and "finished")

    def interrupt(_):
        release.set()
        raise KeyboardInterrupt

    monkeypatch.setattr(queue.time, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        queue.serve(db, False)
    assert db.execute("SELECT status,result FROM jobs").fetchall() == [("done", '"finished"')]
    db.close()
