"""CPU-only time and traced peak allocations, excluding source PCM."""

import os
import time
import tracemalloc

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.streaming import stream_log_mel


def benchmark(seconds, bins):
    cfg = FeatureConfig(n_mels=bins)
    audio = np.random.default_rng(42).normal(0.04, 0.12, seconds * cfg.sr).astype("f")

    def chunks():
        for i in range(0, len(audio), 16384):
            yield audio[i : i + 16384]

    def offline():
        return log_mel(normalize(audio), cfg).shape[1]

    def streaming():
        return sum(block.shape[1] for block in stream_log_mel(chunks, cfg))

    original = log_mel(normalize(audio), cfg)
    result = np.concatenate(list(stream_log_mel(chunks, cfg)), axis=1)
    print(seconds, bins, original.shape[1], float(np.max(np.abs(original - result))))
    np.testing.assert_allclose(result, original, atol=1e-5, rtol=1e-6)
    del original, result
    for fn in [offline, streaming]:
        frames = fn()
        times = []
        for _ in range(7):
            start = time.perf_counter()
            count = fn()
            times.append(1000 * (time.perf_counter() - start))
            assert count == frames
        tracemalloc.start()
        fn()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(fn.__name__, np.median(times), peak / 2**20)


if __name__ == "__main__":
    for duration in (10, 60):
        for resolution in (64, 128):
            benchmark(duration, resolution)
