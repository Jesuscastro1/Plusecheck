"""Measure local JSON service latency for 15 seconds of synthetic audio."""

import base64
import json
import platform
import sqlite3
import time
import tracemalloc
from pathlib import Path

import numpy as np
from app.monitor import Monitor, dumps, wav


def measure(policy, clips):
    db = sqlite3.connect(":memory:")
    try:
        api = Monitor(db)
        token = "a" * 64
        meta = dict(
            policy=policy,
            manufacturer="Fixture",
            model="A",
            category="fan",
            mode="fixed",
            device="test",
            position="same",
            condition="normal",
        )
        mid = api.handle(token, "POST", "machines", meta)["id"]
        path = f"machines/{mid}/"
        profile = api.handle(
            token, "POST", path + "enrollment", dict(clips=clips[:5], verified=True)
        )
        if profile["state"] != "verified":
            raise RuntimeError("Fixture enrollment failed")
        durations = []
        for i, clip in enumerate(clips[5:]):
            request = dumps(dict(meta, clip=clip))
            if i == 6:
                tracemalloc.start()
            start = time.perf_counter()
            response = api.handle(token, "POST", path + "analyze", json.loads(request))
            payload = dumps(response).encode()
            elapsed = time.perf_counter() - start
            if not response["events"]:
                raise RuntimeError("Expected injected event")
            if i == 6:
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                return dict(
                    first_ms=durations[0],
                    warm_median_ms=float(np.median(durations[1:])),
                    calls_ms=durations,
                    python_peak_bytes=peak,
                    output_bytes=len(payload),
                )
            durations.append(elapsed * 1000)
        raise ValueError("Need twelve clips")
    finally:
        db.close()


def main():
    start = time.perf_counter()
    rng = np.random.default_rng(41)
    clips = []
    for i in range(12):
        x = rng.normal(0, 0.01, 240000).astype("float32")
        if i >= 5:
            x[32000:48000] += 0.2 * np.sin(np.arange(16000) * 2 * np.pi * 3000 / 16000)
        clips.append(base64.b64encode(wav(x)).decode())
    results = {p: measure(p, clips) for p in ("v4_control", "v41_advisory")}
    out = dict(
        agent=12,
        git_commit="bb76769",
        experiment_id="V41-E034-service",
        seed=41,
        fixture="synthetic mono 16 kHz, 15 s, five healthy references",
        platform=platform.platform(),
        python=platform.python_version(),
        results=results,
        limitations="In-memory SQLite, no network, no device or browser. Python allocations only.",
        runtime_s=time.perf_counter() - start,
        reproduce="python -m experiments.v41.latency",
    )
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    main()
