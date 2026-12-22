import json

import numpy as np
import pytest
from pulsecheck_dsp.personal import CFG, _events, analyze, enroll, listen


def test_interval_needs_four_regular_onsets() -> None:
    z = np.zeros((64, 80), dtype=np.float32)
    z[12, [1, 11, 21, 31]] = 7
    hits = _events(z, z)
    assert len(hits) == 4
    assert all(h["repetition_s"] == pytest.approx(10 * CFG.hop / CFG.sr) for h in hits)
    z[12, 60] = 8
    assert all(h["repetition_s"] is None for h in _events(z, z))


def test_personal() -> None:
    rng = np.random.default_rng(44)
    references = {str(i): rng.normal(0, 0.01, 80000).astype(np.float32) for i in range(5)}
    base = json.loads(json.dumps(enroll(references, mode="run", verified=True)))
    assert base["state"] == "verified"
    current = rng.normal(0, 0.01, 80000).astype(np.float32)
    control = analyze(base, current, mode="run")
    current[32000:48000] += 0.25 * np.sin(2 * np.pi * 3000 * np.arange(16000) / 16000)
    result = analyze(base, current, mode="run")
    assert result["score"] > control["score"]
    event = max(result["events"], key=lambda e: e["score"])
    assert event["start_s"] < 2.1 and event["end_s"] > 2.9
    assert abs(event["peak_hz"] - 3000) < 200
    original = current.copy()
    assert listen(current, result, event_id=event["id"]).size < current.size
    enhanced = listen(current, result)
    assert enhanced.shape == current.shape and np.max(np.abs(enhanced)) <= 1
    np.testing.assert_array_equal(original, current)
    with pytest.raises(ValueError, match="mode"):
        analyze(base, current, mode="idle")
    with pytest.raises(ValueError, match="duplicates"):
        analyze(base, references["0"], mode="run")
    references["0"] *= 10
    rejected = enroll(references, mode="run")
    assert rejected["state"] == "re_enrollment_recommended"
    assert rejected["reviews"]["0"]["reasons"]
    with pytest.raises(ValueError):
        analyze(rejected, current, mode="run")
    references["0"] *= 0
    assert enroll(references, mode="run")["state"] == "insufficient_recording_quality"


def test_all_sizes_and_durations() -> None:
    rng = np.random.default_rng(80)
    refs = {
        str(i): rng.normal(0, 0.01, 16000 * [5, 10, 15, 30][i % 4]).astype(np.float32)
        for i in range(15)
    }
    for n in (1, 3, 5, 10, 15):
        selection = dict(list(refs.items())[:n])
        state = enroll(selection, mode="idle")["state"]
        assert state == ("unverified" if n < 5 else "provisional")
    assert (
        enroll({"a": refs["0"], "b": refs["0"]}, mode="idle")["state"]
        == "insufficient_recording_quality"
    )
    mismatch = enroll({"a": refs["0"], "b": refs["1"] * 10}, mode="idle")
    assert mismatch["state"] == "inconsistent_operating_conditions"
    for i in range(6):
        refs[str(i)] *= 10
    assert enroll(refs, mode="idle")["state"] == "re_enrollment_recommended"


def test_highest_mel_bin() -> None:
    rng = np.random.default_rng(19)
    refs = {"a": rng.normal(0, 0.01, 80000).astype(np.float32)}
    base = enroll(refs, mode="steady")
    query = rng.normal(0, 0.01, 80000).astype(np.float32)
    query[32000:48000] += 0.25 * np.sin(2 * np.pi * 7800 * np.arange(16000) / 16000)
    result = analyze(base, query, mode="steady")
    maps = result["maps"]
    assert len(maps["frequency_hz"]) == len(maps["current_db"]) == 64
    peak = max(result["events"], key=lambda e: e["score"])
    assert peak["peak_hz"] == maps["frequency_hz"][-1]
    assert peak["high_hz"] == 8000
