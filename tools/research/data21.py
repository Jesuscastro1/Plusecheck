"""Development-only feature cache with immutable folds and synthetic selection pairs."""

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from crossed import fixture, load_wav, log_mel, normalize
from event_audit import SOURCE, cached_examples
from full_source import fold
from matrix import cached
from screen import ROOT, FeatureConfig, digest, feature

BASE = Path("ml/artifacts/corrections")
UNITS = ["id_00", "id_02", "id_04"]


def config(key):
    if key == "B4":
        return FeatureConfig(n_mels=128, n_fft=2048, hop=256)
    if key in ("V2", "Slim") or (key.startswith("DN") and key != "DN2"):
        return FeatureConfig()
    if key == "Cut64":
        return FeatureConfig(fmin=100)
    return FeatureConfig(
        n_mels=128,
        n_fft=2048 if key == "FFT2048" else 1024,
        fmin={"Hz50": 50, "Raw128": 20, "Drop": 20, "FFT2048": 20}.get(key, 100),
    )


def split(m, u):
    train, val, test = fold(m, u)
    with SOURCE.open() as f:
        blocked = {r["path"] for r in csv.DictReader(f)}
    proxy = sorted(set(val) - blocked, key=lambda p: digest(p.encode()))[:24]
    assert len(proxy) == 24 and not set(proxy) & (set(train) | set(test) | blocked)
    return train, proxy, [p for p in val if p not in proxy], test


def synth(paths, cfg):
    for i, p in enumerate(paths):
        audio, sr = load_wav(ROOT / p)
        assert sr == cfg.sr
        mixed, _ = fixture(
            audio,
            92100 + i,
            ("tone", "burst", "sweep")[i % 3],
            (64, 256, 1024)[i // 3 % 3],
            10 * (i // 9 % 2),
        )
        yield log_mel(normalize(mixed, cfg.gain_db), cfg)


@lru_cache(1)
def data(m, u, cfg):
    train, proxy, val, test = split(m, u)
    folder = BASE / "data" / cfg.fingerprint() / f"{m}_{u}"
    folder.mkdir(parents=True, exist_ok=True)

    def get(name, values):
        path = folder / (name + ".npy")
        if not path.exists():
            a = np.stack(list(values))
            with path.with_suffix(".tmp").open("wb") as f:
                np.save(f, a, allow_pickle=False)
            path.with_suffix(".tmp").replace(path)
        return np.load(path, mmap_mode="r", allow_pickle=False)

    def stack(name, paths):
        return get(name, (cached(p, cfg) for p in paths))

    result = (
        stack("train", train),
        np.concatenate([stack("clean", proxy), get("mixed", synth(proxy, cfg))]),
        stack("val", val),
        stack("test", test),
        get("events", (x[1] for x in cached_examples(m, u, cfg))),
    )
    feature.cache_clear()
    return result


if __name__ == "__main__":
    for key in ("V2", "Cut64", "Raw128", "Hz50", "FFT2048", "V2.1"):
        for u in UNITS:
            for m in ("fan", "pump"):
                print(key, m, u, [x.shape for x in data(m, u, config(key))], flush=True)
