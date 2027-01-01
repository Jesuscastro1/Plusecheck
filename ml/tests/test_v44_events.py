"""Regression checks for signed extraction, onset tolerance and candidate controls."""

import numpy as np
import pytest
from pulsecheck_dsp.localization import EDGES, HZ, STEP, events

from experiments.v44.events import SR, bursts, channels, components, onset_matches, repeat


@pytest.mark.parametrize("n", [128, 256, 512])
@pytest.mark.parametrize("edge", [0, -1])
def test_waveform_edges_and_silence(n, edge):
    x = np.zeros(SR)
    assert all(not bursts(v, 1) for v in channels(x, n).values())
    x[edge] = 1
    hits = bursts(channels(x, n)["high"], 1)
    assert len(hits) == 1
    assert 0 <= hits[0]["start_s"] < hits[0]["end_s"] <= 1
    assert abs(hits[0]["start_s"] - (edge == -1)) <= 0.016


def test_nonfinite_and_duplicate_rejection():
    with pytest.raises(ValueError):
        channels(np.array([np.nan]), 128)
    assert onset_matches([0.0, 0.002], [0.0]) == [0.0]
    assert len(onset_matches([0.01, 0.02], [0.0, 0.015])) == 2
    assert onset_matches([0.011], [0.0]) == []


@pytest.mark.parametrize("method", range(6))
def test_opposite_changes_and_support(method):
    z = np.zeros((len(HZ), 12))
    z[0, 0] = 7
    z[12, 4:8] = 8
    z[13, 4:8] = 8
    delta = z.copy()
    delta[13] *= -1
    hits = components(z, delta, method)
    assert sorted(h["change_db"] for h in hits) == [-8, 8]
    if not method:
        assert hits == events(z, delta)
    if method >= 3:
        for h in hits:
            i = 12 if h["change_db"] > 0 else 13
            assert h["area_s_hz"] == pytest.approx(4 * STEP * np.diff(EDGES)[i])
            assert h["integrated_z_s_hz"] == pytest.approx(8 * h["area_s_hz"])
            assert h["score"] == pytest.approx(8)


def test_unresolved_tracks_and_jitter():
    z = np.zeros((len(HZ), 10))
    z[10:15, 3:6] = 5
    z[[10, 14], 3:6] = 9
    assert components(z, z, 3)[0]["ambiguous"]
    assert len(components(z, z, 4)) == 2
    hits = [dict(start_s=i * 0.21, peak_hz=HZ[10 + i % 2]) for i in range(4)]
    repeat(hits)
    assert all(h["repetition_s"] == pytest.approx(0.21) for h in hits)
