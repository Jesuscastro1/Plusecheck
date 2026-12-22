import numpy as np
import pytest
from pulsecheck_dsp.config import DEFAULT_FEATURES
from pulsecheck_dsp.melspec import mel_centers
from pulsecheck_ml.localization import (
    KINDS,
    anomaly_heatmap,
    event_metrics,
    events,
    extract_residual_map,
    fit_reference,
    inject,
    merge_patches,
    score_recording,
)


def test_residual_overlap_and_padding():
    x = np.ones((2, 3, 4))
    y = x.copy()
    y[1] += 2
    y[1, :, -1] = 99
    r, p = extract_residual_map(x, y, [0, 2], 5)
    np.testing.assert_array_equal(r, np.tile([0, 0, 2, 2, 4], (3, 1)))
    np.testing.assert_array_equal(p, [0, 4])
    ref = fit_reference([np.zeros_like(r), np.ones_like(r)])
    z = anomaly_heatmap(r, ref)
    np.testing.assert_array_equal(z[0], [0, 0, 3, 3, 7])
    scores = score_recording(r, p, ref)
    assert scores["combined"] == 2 and scores["max"] == 4
    assert scores["calibrated"] == pytest.approx(2.6)
    with pytest.raises(ValueError):
        merge_patches(x, [0, 5], 8)


def test_event_support_and_ranking():
    cfg = DEFAULT_FEATURES
    h = np.zeros((cfg.n_mels, 12))
    assert events(h, cfg, 1) == []
    h[10, [0, 3]] = 7
    h[20:22, 11] = 8
    a, b = events(h, cfg, 0.4)
    assert a["start_seconds"] == 11 * 512 / 16000 and a["end_seconds"] == 0.4
    assert b["duration_seconds"] == (3 * 512 + 1024) / 16000
    edges = mel_centers(cfg)
    assert a["frequency_low_hz"] == edges[20]
    assert a["frequency_high_hz"] == edges[23]
    assert event_metrics([a, b], a, 0.4)["fp"] == 1
    assert event_metrics([a, b], None, 0.4)["fp"] == 2
    assert event_metrics([], a, 0.4)["fn"] == 1
    assert event_metrics([a], a, 0.4)["frequency_iou"] == 1


@pytest.mark.parametrize("kind", KINDS)
def test_synthetic(kind):
    audio = np.random.default_rng(0).normal(0, 0.01, 32000).astype(np.float32)
    original = audio.copy()
    mixed, truth = inject(audio, 16000, kind, 42, 6)
    np.testing.assert_array_equal(audio, original)
    np.testing.assert_array_equal(mixed, inject(audio, 16000, kind, 42, 6)[0])
    s = slice(round(truth["start_seconds"] * 16000), round(truth["end_seconds"] * 16000))
    assert 20 * np.log10(
        np.linalg.norm(audio[s]) / np.linalg.norm((mixed - audio)[s])
    ) == pytest.approx(6)
    assert 0 <= truth["frequency_low_hz"] < truth["frequency_high_hz"] <= 8000


def test_silent_fixture_rejected():
    with pytest.raises(ValueError):
        inject(np.zeros(16000), 16000, "tone", 0, 0)
