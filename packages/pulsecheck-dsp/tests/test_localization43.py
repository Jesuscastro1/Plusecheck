"""Fixed physical invariants independent of the synthetic localization challenge."""

import numpy as np
import pytest
from pulsecheck_dsp import personal


def test_legacy_simultaneous_collapse():
    z = np.zeros((64, 6), np.float32)
    z[[5, 45], :] = 9
    assert len(personal._events(z, z)) == 1


def test_components():
    from pulsecheck_dsp.localization import events

    z = np.zeros((64, 9), np.float32)
    z[[5, 45], :] = 9
    z[45, 3] = 0
    z[6, :] = -8
    z[29, 2] = 6
    hits = events(abs(z), z)
    assert len(hits) == 3
    assert len({h["id"] for h in hits}) == 3
    assert all(h["start_s"] == 0 and h["end_s"] == 0.32 for h in hits)
    assert sorted(np.sign(h["change_db"]) for h in hits) == [-1, 1, 1]
    assert events(z * 0, z * 0) == []


def test_impulses_and_ties():
    from pulsecheck_dsp.localization import events

    z = np.zeros((64, 40), np.float32)
    z[:, 1::10] = 6
    hits = events(z, z)
    assert len(hits) == 4
    assert all(e["repetition_s"] == pytest.approx(0.32) for e in hits)
    assert hits[0]["high_hz"] == 8000
    assert hits[0]["low_hz"] == 20
    for value in (np.nan, np.inf, -1):
        z[0, 0] = value
        with pytest.raises(ValueError):
            events(z, z)


def test_preview():
    from pulsecheck_dsp.localization import events, preview

    t = np.arange(80000) / 16000
    audio = (0.48 * np.sin(2 * np.pi * 1000 * t) + 0.48 * np.sin(2 * np.pi * 4000 * t)).astype(
        np.float32
    )
    original = audio.copy()
    db = personal._db(audio)
    z = np.zeros_like(db)
    from pulsecheck_dsp.melspec import mel_centers

    centers = mel_centers(personal.CFG)[1:-1]
    z[np.argmin(abs(centers - 1000)), :] = 10
    z[np.argmin(abs(centers - 4000)), :] = -10
    hits = events(abs(z), z)
    result = dict(events=hits, maps=dict(difference_db=z), sha256=personal._hash(audio))
    chosen = next(h["id"] for h in hits if h["change_db"] > 0)
    missing = next(h["id"] for h in hits if h["change_db"] < 0)
    clip = preview(audio, result, chosen)
    assert abs(clip).max() <= 1
    fft = abs(np.fft.rfft(clip))
    assert fft[5000] > 4 * fft[20000]
    np.testing.assert_array_equal(original, audio)
    with pytest.raises(ValueError):
        preview(audio, result, missing)
    with pytest.raises(ValueError):
        preview(audio, result, chosen, intensity=np.inf)
