from pathlib import Path

import numpy as np
import pytest
from pulsecheck_dsp.enhancement import gated_playback
from pulsecheck_dsp.windows import aligned_patches, patches
from pulsecheck_ml.localization import merge_patches


@pytest.mark.parametrize("n", [1, 32, 33, 303, 304, 311, 320])
def test_tail_coverage(n):
    x = np.arange(4 * n, dtype=np.float32).reshape(4, n)
    for extract in [patches, aligned_patches]:
        blocks, starts = extract(x)
        coverage = np.zeros(n)
        for start in starts:
            coverage[start : start + 32] += 1
        assert coverage.min() >= 1
        np.testing.assert_array_equal(merge_patches(blocks, starts, n), x)
        if extract is aligned_patches:
            assert starts[-1] == max(n - 32, 0)


def test_gate_requires_opt_in_and_detection():
    x = np.ones(16000, dtype="f") * 0.5
    y = x / 2
    spans = [(0.2, 0.4), (0.3, 0.5)]
    np.testing.assert_array_equal(gated_playback(x, y, spans), x)
    np.testing.assert_array_equal(gated_playback(x, y, [], enabled=True), x)
    out = gated_playback(x, y, spans, enabled=True)
    np.testing.assert_array_equal(out[:3200], x[:3200])
    np.testing.assert_array_equal(out[8000:], x[8000:])
    np.testing.assert_array_equal(out[3500:7600], y[3500:7600])


def test_tone_survives_channel_zero_loader(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools" / "research"))
    from event_audit import check_loader, fixture, matched, oracle

    x = np.random.default_rng(42).normal(0, 0.04, 160000).astype("f")
    mixed, truth = fixture(x, 4200, "tone", 64, 10)
    result = check_loader(x, mixed, truth)
    assert result["inside_peak"] > 0.1
    assert result["inside_peak"] > 10 * result["outside_time_peak"]
    assert oracle(truth) == pytest.approx(0.4)
    detection = {**truth, "end_seconds": truth["start_seconds"] + 0.2}
    for kind, tp in [("tone", 0), ("burst", 1)]:
        row = matched([detection], truth, {"kind": kind, "ms": 64})
        assert row["old_tp"] == 0 and row["tp"] == tp
