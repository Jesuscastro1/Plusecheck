"""Healthy-only state ablations. All acoustic states are exploratory."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

from experiments.v4.development import load
from experiments.v41.states import rule, windows
from experiments.v41.study import assess
from experiments.v42.common import banks, dataset

ROOT = Path(".cache/v42")
FLAGSHIP = "S_robust"


def cached(data):
    path = ROOT / "statewindows.npz"
    key = hashlib.sha256(json.dumps([b["paths"].tolist() for b in data]).encode()).hexdigest()
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["key"]) == key:
                return [archive[str(i)] for i in range(len(data))]
    result = []
    for b in data:
        result.append(np.stack([windows(load(p)) for p in b["paths"]]))
        print(len(result), "window banks", flush=True)
    np.savez(path, key=key, **{str(i): x for i, x in enumerate(result)})
    return result


def weight(r):
    # Downweight large deviations but never discard a recording.
    offset = np.mean(abs(r - np.median(r, axis=0)), axis=1)
    base = np.median(offset)
    scale = max(0.25, 1.4826 * np.median(abs(offset - base)))
    z = np.maximum(0, offset - base) / scale
    w = 1 / (1 + (z / 2) ** 2)
    return w / w.sum(), z > 3


def diverse(values, count):
    if not 1 <= count <= len(values):
        raise ValueError("Insufficient references")
    d = cdist(values, values, "cityblock")
    chosen = [int(np.argmin(d.sum(axis=1)))]
    while len(chosen) < count:
        nearest = d[:, chosen].min(axis=1)
        nearest[chosen] = -1
        chosen.append(int(np.argmax(nearest)))
    return chosen


def descriptor(frames):
    codes = rule(frames.reshape(-1, 7)).reshape(-1, 10)
    return np.column_stack(
        [
            np.median(frames, axis=1),
            (codes[:, 0:3] == 1).mean(axis=1),
            (codes[:, -3:] == 2).mean(axis=1),
            (codes == 0).mean(axis=1),
        ]
    )


def distances(x, refs):
    return cdist(x, np.median(refs, axis=0, keepdims=True), "cityblock").ravel() / x.shape[1]


def methods(env, st, idx, other, other_st):
    x = env[:208]
    r = env[idx]
    w, warn = weight(r)
    floor = np.array([1, 1, 0.05, 100, 100, 0.02, 0.02, 0.1, 0.1, 0.1])
    scale = np.maximum(np.std(st[idx], axis=0), floor)
    s = cdist(st[:208] / scale, st[idx] / scale) / np.sqrt(len(scale))
    soft = softmax(-s, axis=1)
    personal = np.mean(abs(x - soft @ r), axis=1)
    prototypes = np.mean(r, axis=0)
    cross = cdist(x, r, "cityblock") / r.shape[1]
    population = other_st.reshape(-1, st.shape[1])
    cen = np.median(population, axis=0)
    sd = np.maximum(np.std(population, axis=0), floor)
    # Broad low/high level split from the other five enrollment banks only.
    level = (population[:, 0] > cen[0]).astype(int)
    if level.min() != level.max():
        centers = np.stack([population[level == j].mean(axis=0) for j in range(2)])
        codes = cdist(st / sd, centers / sd).argmin(axis=1)
        match = codes[:208, None] == codes[idx][None, :]
        weights = match.astype(float) + 0.2
        population_proto = (weights / weights.sum(axis=1, keepdims=True)) @ r
    else:
        population_proto = prototypes
    return dict(
        S_single=distances(x, r),
        S_multi=cross.min(axis=1),
        S_soft=personal,
        S_popstate=np.mean(abs(x - population_proto), axis=1),
        S_robust=cdist(x, (w @ r)[None, :], "cityblock").ravel() / r.shape[1],
        S_shrink=np.mean(abs(x - (0.9 * prototypes + 0.1 * other.mean(axis=(0, 1)))), axis=1),
        S_state_nearest=cross[np.arange(len(x)), s.argmin(axis=1)],
    ), warn


def main():
    start = time.perf_counter()
    data, y = dataset()
    frames = cached(data)
    states = [descriptor(f) for f in frames]
    env = [b["10_envelope"].astype(float) for b in data]
    runs = []
    stress = []
    for draws in (5, 30, 100):
        ids = np.stack([banks(b, draws) for b in data])
        t = time.perf_counter()
        scores = {}
        for d in range(draws):
            e = np.stack([x[idx] for x, idx in zip(env, ids[:, d], strict=True)])
            s = np.stack([x[idx] for x, idx in zip(states, ids[:, d], strict=True)])
            for i in range(6):
                result, warn = methods(
                    env[i], states[i], ids[i, d], np.delete(e, i, 0), np.delete(s, i, 0)
                )
                for key, v in result.items():
                    if key not in scores:
                        scores[key] = np.empty((6, draws, 208))
                    scores[key][i, d] = v
                if draws == 5:
                    shift = e[i].copy()
                    shift[0] += 6
                    stress.append([warn.mean(), weight(shift)[1][0]])
        if not all(np.isfinite(a).all() for a in scores.values()):
            raise ValueError("Invalid scores")
        path = ROOT / f"states{draws}.npz"
        np.savez(path, **scores)
        runs.append(
            dict(
                draws=draws,
                methods=list(scores),
                seconds=time.perf_counter() - t,
                bank_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                artifact=str(path),
            )
        )
        print(draws, runs[-1]["seconds"], flush=True)
    # Supplement only. Selection sees all 15 source clips, unlike the primary protocol.
    supplement = {}
    for k in (1, 2, 3, 5, 10, 15):
        for mode in ("manifest", "diverse"):
            values = []
            for i, b in enumerate(data):
                curves = []
                for pool in b["banks"]:
                    assert min(pool) >= 208 and len(set(pool)) == 15
                    selected = pool[:k] if mode == "manifest" else pool[diverse(env[i][pool], k)]
                    curves.append(distances(env[i][:208], env[i][selected]))
                values.append(curves)
            supplement[f"{mode}_{k}"] = assess(y, np.array(values))
    record = dict(
        agent=6,
        track="healthy-only",
        flagship=FLAGSHIP,
        source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cache_hash=hashlib.sha256((ROOT / "statewindows.npz").read_bytes()).hexdigest(),
        runtime_s=time.perf_counter() - start,
        primary=runs,
        supplement=supplement,
        reference_flag_rate=np.mean(stress, axis=0).tolist(),
        reproduction="uv run python -m experiments.v42.states",
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf8"
    )
    print(record["reference_flag_rate"], {k: round(v["auc"], 4) for k, v in supplement.items()})


if __name__ == "__main__":
    main()
