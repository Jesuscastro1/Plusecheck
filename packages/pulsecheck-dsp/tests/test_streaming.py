import numpy as np
import pytest
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.melspec import log_mel
from pulsecheck_dsp.normalize import normalize
from pulsecheck_dsp.streaming import stream_log_mel


@pytest.mark.parametrize("length", [1, 1023, 1024, 1025, 1535, 1536, 160000])
@pytest.mark.parametrize("fft,hop,bins", [(1024, 512, 64), (2048, 256, 128), (1024, 1024, 64)])
def test_replay(length, fft, hop, bins):
    cfg = FeatureConfig(n_fft=fft, hop=hop, n_mels=bins, gain_db=-5.5)
    x = np.random.default_rng(42).normal(0.2, 0.04, length).astype("f")
    sizes = iter([517, 1337])

    def chunks():
        step = next(sizes)
        for i in range(0, length, step):
            yield x[i : i + step]

    expected = log_mel(normalize(x, cfg.gain_db), cfg)
    actual = np.concatenate(list(stream_log_mel(chunks, cfg)), axis=1)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-6)


def test_tiny_chunks_and_dc():
    x = np.full(1543, 0.25, dtype="f")
    x[1024] = 0.75
    actual = np.concatenate(list(stream_log_mel(lambda: np.split(x, len(x)))), axis=1)
    np.testing.assert_allclose(actual, log_mel(normalize(x)), atol=1e-5)


@pytest.mark.parametrize(
    "before,after", [([], []), ([1], []), ([1], [1, 2]), ([1], [np.nan]), ([np.inf], [0])]
)
def test_bad_source(before, after):
    copies = iter([before, after])
    with pytest.raises(ValueError):
        list(stream_log_mel(lambda: [np.array(next(copies), dtype="f")]))
