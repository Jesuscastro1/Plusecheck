"""Application replay and paired recording-condition stress on six development units."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from pulsecheck_dsp import conditions, personal
from scipy.signal import lfilter, resample_poly
from sklearn.metrics import roc_auc_score

from experiments.v41.cache import UNITS, load
from experiments.v42.common import banks, dataset

from .replay import CACHE, OUT


def perturb(x, rng):
    t = np.arange(len(x)) / 16000
    yield "clean", x
    for gain in (-12, -6, -3, 3, 6, 12):
        yield f"{gain:+}dB", x * 10 ** (gain / 20)
    impulses = x.copy()
    impulses[::8000] += 0.2
    yield "impulse", impulses
    yield "rumble", x + 0.03 * np.sin(2 * np.pi * 50 * t)
    yield "noise", x + rng.normal(0, x.std() / 3, len(x))
    yield "response", lfilter([0.5, 0.5], [1], x)
    yield "time shift", np.roll(x, 2000)
    yield "clip", np.clip(x * 3, -0.1, 0.1) * 10
    yield "resampled", resample_poly(resample_poly(x, 3, 4), 4, 3)
    yield "speed", resample_poly(x, 100, 101)
    yield "short", x[:80000]


def run(b, unit):
    start = time.perf_counter()
    rng = np.random.default_rng(43)
    idx = banks(b)[0]
    recordings = {str(i): load(b["paths"][i]) for i in idx}
    ref = personal.enroll(recordings, mode="development")
    info = dict(state=ref["state"], stress={}, files=208)
    index = np.flatnonzero(b["labels"] == 0)[0]
    x = load(b["paths"][index])
    original = conditions.describe(x)
    for key, clip in perturb(x, rng):
        a = conditions.compare(original, conditions.describe(np.clip(clip, -1, 1).astype("f")))
        info["stress"][key] = dict(
            gain=a["gain_db"],
            shape=a["shape_db"],
            raw=float(np.median(np.abs(a["raw_band_change_db"]))),
            warning=bool(a["guidance"]),
        )
    scores = []
    if "center_db" in ref:
        for path, label in zip(b["paths"][:208], b["labels"], strict=True):
            clip = load(path)
            try:
                result = personal.analyze(ref, clip, mode="development")
            except ValueError as exc:
                reasons = info.setdefault("rejected", {})
                reasons[str(exc)] = reasons.get(str(exc), 0) + 1
                continue
            scores.append((int(label), result["score"], bool(result["events"])))
    info["coverage"] = len(scores) / 208
    if scores:
        y, s, event = np.array(scores).T
        info.update(
            auc=float(roc_auc_score(y, s)) if len(set(y)) == 2 else None,
            normal_highlight=float(event[y == 0].mean()),
            abnormal_highlight=float(event[y == 1].mean()),
        )
    info["seconds"] = time.perf_counter() - start
    print(unit, info["state"], info["coverage"], info.get("auc"), flush=True)
    return info


if __name__ == "__main__":
    data, _ = dataset()
    CACHE.mkdir(parents=True, exist_ok=True)
    stamp = hashlib.sha256((OUT / "manifest.json").read_bytes())
    for module in (conditions, personal, personal.events, run):
        import inspect

        stamp.update(Path(inspect.getfile(module)).read_bytes())
    results = {}
    for u, b in zip(UNITS, data, strict=True):
        checkpoint = CACHE / (u.replace("/", "_") + "-" + stamp.hexdigest()[:16] + ".json")
        if not checkpoint.exists():
            temporary = checkpoint.with_suffix(".tmp")
            temporary.write_text(json.dumps(run(b, u), allow_nan=False))
            temporary.replace(checkpoint)
        results[u] = json.loads(checkpoint.read_text())
    (OUT / "conditions.json").write_text(json.dumps(results, indent=2) + "\n")
