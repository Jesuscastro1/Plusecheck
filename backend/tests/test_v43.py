import base64
import io
from itertools import permutations
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from app.history import trend
from app.monitor import decode
from pulsecheck_dsp import conditions


def row(*changes, mode="run", score=10):
    return dict(
        mode=mode,
        original_score=score,
        events=[dict(id=str(i), low_hz=1, high_hz=5, change_db=v) for i, v in enumerate(changes)],
    )


@pytest.mark.parametrize("change,expected", [(2, False), (-2, True)])
def test_return_after_gap(change, expected):
    assert trend([row(-2), row(), row(change)])["recurring"] is expected


def test_unrelated_growth():
    rows = [row(2, score=i) for i in range(1, 5)]
    assert trend(rows)["state"] == "stable"
    assert not trend([row(2), row(2, mode="idle")])["recurring"]


def test_order():
    rng = np.random.default_rng(24)
    clips = [rng.normal(0, 0.01, 80000).astype("f") * (1 + i * 0.1) for i in range(5)]
    descriptions = {id(x): conditions.describe(x) for x in clips}
    with patch.object(conditions, "describe", side_effect=lambda x: descriptions[id(x)]):
        selected = set()
        for perm in permutations(clips):
            bank = {str(i): x for i, x in enumerate(perm)}
            review = conditions.review(bank)
            selected.add((id(bank[review["medoid"]]), review["reference"]["level_dbfs"]))
        assert len(selected) == 1


def test_one_to_one_drift_and_conditions():
    a = row(3)
    b = row(3, 3)
    b["events"][0].update(low_hz=2, high_hz=6)
    assert sorted(e["matches"] for e in trend([a, b])["event_progression"]) == [0, 1]
    assert not trend([a, dict(b, conditions={"guidance": ["gain"]})])["recurring"]
    assert trend([a, row()])["state"] == "resolved in this scan"


@pytest.mark.parametrize("rate,seconds", [(16000, 5), (44100, 6), (48000, 7)])
@pytest.mark.parametrize("silent_first", [True, False])
def test_pcm_time_and_amplitude(rate, seconds, silent_first):
    t = np.arange(rate * seconds) / rate
    x = 0.25 * np.sin(2 * np.pi * 440 * t)
    buf = io.BytesIO()
    left = np.zeros_like(x) if silent_first else x
    sf.write(buf, np.stack([left, -x], 1), rate, format="WAV", subtype="PCM_16")
    audio = decode(base64.b64encode(buf.getvalue()).decode())
    assert len(audio) == 16000 * seconds
    assert np.abs(np.fft.rfft(audio)).argmax() == 440 * seconds
    assert np.sqrt(np.mean(audio**2)) == pytest.approx(0.25 / np.sqrt(2), abs=0.0001)


def test_provisional_steady_contamination():
    from pulsecheck_dsp import personal

    rng = np.random.default_rng(43)
    t = np.arange(80000) / 16000

    def clip(level):
        return (rng.normal(0, 0.01, t.size) + level * np.sin(2 * np.pi * 800 * t)).astype("f")

    ref = personal.enroll({str(i): clip(0.05) for i in range(5)}, mode="run")
    original = list(ref["center_db"])
    for level in (0.05, 0.06, 0.07, 0.08):
        personal.analyze(ref, clip(level), mode="run")
    assert ref["state"] == "provisional" and ref["center_db"] == original


@pytest.mark.parametrize("container", ["WAV", "WAVEX"])
def test_24_bit_containers(container):
    buf = io.BytesIO()
    x = 0.25 * np.sin(2 * np.pi * 440 * np.arange(48000 * 5) / 48000)
    sf.write(buf, x, 48000, format=container, subtype="PCM_24")
    assert len(decode(base64.b64encode(buf.getvalue()).decode())) == 80000


def test_other_container_is_named_in_the_error():
    buf = io.BytesIO()
    sf.write(buf, np.zeros(80000), 16000, format="FLAC")
    with pytest.raises(ValueError, match="Use a WAV file"):
        decode(base64.b64encode(buf.getvalue()).decode())
