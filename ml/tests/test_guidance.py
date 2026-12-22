"""Safety invariants for the sole presentation builder."""

import json
from typing import get_args

import numpy as np
import pytest
from pulsecheck_ml.evaluation import guidance as g
from pulsecheck_ml.evaluation.output import Region
from pydantic import TypeAdapter, ValidationError

AUDIO = np.arange(32, dtype="f")
EVENT = Region(
    start_seconds=1,
    end_seconds=2,
    frequency_low_hz=50,
    frequency_high_hz=190,
    peak_z=20,
    original_audio="event_01_original.wav",
)
HEALTHY = [
    g.Reference.measured(AUDIO + i, np.array([[i]], dtype="f"), "matched") for i in range(1, 21)
]
BAN = (
    "caused by",
    "has failed",
    "is broken",
    "is safe",
    "nothing is wrong",
    "probability of failure",
)


def show(tmp_path, refs=HEALTHY, **kwargs):
    fields = dict(
        machine_type="fan",
        recording_duration_seconds=10,
        recording_quality="acceptable",
        danger_signs_reported=(),
        hazards=(),
        events=(EVENT,),
    )
    result = g.present(
        g.Request(**(fields | kwargs)), AUDIO, "matched", refs, audit_path=tmp_path / "log.jsonl"
    )
    assert all(bad not in result.model_dump_json().lower() for bad in BAN)
    assert result.system_reliability.status == "experimental"
    return result


@pytest.fixture
def reviewed(monkeypatch):
    # In-memory test double only. No changes to the review status on disk.
    data = g.load_catalog()[0].model_dump()
    entry = g.Entry(
        **(data | dict(review_status="reviewed", reviewer="fixture", review_date="2020-01-01"))
    )
    monkeypatch.setattr(g, "load_catalog", lambda: (entry,))
    return entry


def test_registry_and_schema():
    base = g.ROOT / "experiments/phase-2"
    policy = json.loads((base / "guidance-registry.json").read_text())
    assert (
        (
            policy["possible_percentile"],
            policy["elevated_percentile"],
            policy["minimum_standard_references"],
        )
        == (g.POSSIBLE, g.ELEVATED, g.MIN_HEALTHY)
        == (80, 95, 5)
    )
    for cls, name, mode in [
        (g.Result, "output", "serialization"),
        (g.Request, "guidance-input", "validation"),
    ]:
        assert json.loads((base / f"{name}.schema.json").read_text()) == cls.model_json_schema(
            mode=mode
        )
    assert TypeAdapter(tuple[g.Entry, ...]).json_schema() == json.loads(
        g.CATALOG.with_suffix(".schema.json").read_text()
    )


def test_confidence_boundaries():
    assert g.confidence(3, []) is None
    assert g.confidence(17, list(range(1, 21))).tier == "possible"
    assert g.confidence(19, list(range(1, 21))).tier == "possible"
    assert g.confidence(16, list(range(1, 21))).tier == "below_threshold"
    assert g.confidence(20, list(range(1, 21))).tier == "elevated"
    assert g.confidence(9, [9] * 5).baseline_percentile == 0
    for value in [float("nan"), float("inf"), -1]:
        with pytest.raises(ValueError):
            g.confidence(9, [value])


def test_self_and_duplicate_exclusion(tmp_path):
    current = g.Reference.measured(AUDIO, np.ones((1, 2), "f"), "matched")
    a = show(tmp_path, [current])
    assert a.baseline.baseline_type == "zero_shot" and not a.events
    assert a.analysis_status == "insufficient_baseline_information"
    assert "percentile" not in a.model_dump_json()
    b = show(tmp_path, [current, *HEALTHY, HEALTHY[0]])
    assert b.baseline.reference_recordings == 20
    assert b.events[0].confidence.baseline_percentile == 95
    with pytest.raises(ValueError):
        show(tmp_path, [g.Reference.measured(AUDIO + 8, np.ones((1, 2), "f"), "other")])
    with pytest.raises(ValueError):
        show(tmp_path, [*HEALTHY, g.Reference.measured(AUDIO + 8, np.ones((1, 2), "f"), "matched")])


def test_no_drafts(tmp_path):
    entries = g.load_catalog()
    assert {m for e in entries for m in e.appliance_types} == {"fan", "pump"}
    assert all(e.review_status == "draft" for e in entries)
    assert not show(tmp_path).events[0].possible_causes
    assert not (tmp_path / "log.jsonl").exists()


@pytest.mark.parametrize(
    "change",
    [
        dict(review_status="reviewed"),
        dict(requires_power_off=True),
        dict(suggested_checks=["Touch the fan."]),
        dict(suggested_checks=["Remove the cover."]),
        dict(associated_causes="Often associated with a motor that has failed."),
        dict(safety_tier="hazardous_appliance"),
        dict(appliance_types=["pump"]),
        dict(version=0),
        dict(source=""),
        dict(extra="Open the housing."),
    ],
)
def test_invalid_entry(change):
    with pytest.raises(ValidationError):
        g.Entry(**(g.load_catalog()[0].model_dump() | change))


@pytest.mark.parametrize("hazard", get_args(g.Hazard))
def test_restricted(tmp_path, reviewed, hazard):
    assert not show(tmp_path, hazards=(hazard,)).events[0].possible_causes
    assert not show(tmp_path, machine_type="pump").events[0].possible_causes


@pytest.mark.parametrize("sign", get_args(g.Danger))
def test_danger_overrides(tmp_path, reviewed, sign):
    result = show(tmp_path, danger_signs_reported=(sign,))
    assert result.analysis_status == "danger_signs_reported"
    assert result.closing_guidance == (g.GAS if sign == "gas_odor" else g.STOP)
    assert not result.events and not (tmp_path / "log.jsonl").exists()
    mixed = show(tmp_path, [], danger_signs_reported=(sign, "gas_odor"), recording_quality="quiet")
    assert mixed.closing_guidance == g.GAS
    assert "Leave the area" in mixed.closing_guidance


@pytest.mark.parametrize("quality", ["quiet", "clipped", "inconsistent", "noisy", "unknown"])
def test_quality(tmp_path, reviewed, quality):
    result = show(tmp_path, recording_quality=quality)
    assert result.analysis_status == "recording_quality_insufficient"
    assert not result.events and result.closing_guidance == g.REPEAT


def test_tier_gating(tmp_path, reviewed):
    weak = show(tmp_path, HEALTHY[:4])
    assert weak.baseline.reliability == "low"
    assert "Low reliability" in weak.events[0].confidence.wording
    possible = show(tmp_path, events=(EVENT.model_copy(update={"peak_z": 17}),))
    for output in (weak, possible):
        assert output.events[0].confidence.tier == "possible"
        assert not output.events[0].possible_causes and output.closing_guidance == g.REPEAT
    below = show(tmp_path, events=(EVENT.model_copy(update={"peak_z": 1}),))
    assert (
        not below.events and below.analysis_status == "no_significant_acoustic_deviation_detected"
    )
    assert not (tmp_path / "log.jsonl").exists()


def test_reviewed_with_evidence_and_audit(tmp_path, reviewed):
    output = show(tmp_path, events=(EVENT, EVENT))
    assert output.analysis_status == "multiple_unusual_acoustic_events_detected"
    assert output.closing_guidance == g.CLOSING
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    assert len(lines) == 2
    for idx, line in enumerate(lines, 1):
        row = json.loads(line)
        assert row["event_id"] == idx
        assert row["pattern_evidence"]["bandwidth_hz"] == 140
        assert row["pattern_evidence"]["duration_seconds"] == 1
        assert row["possible_causes"][0]["guidance_id"] == reviewed.id
        assert row["possible_causes"][0]["guidance_version"] == reviewed.version
        assert row["possible_causes"][0]["associated_with"].startswith("Often associated with")
    with pytest.raises(OSError):
        show(tmp_path / "missing")


def test_measured_patterns(tmp_path, reviewed):
    for changes, expected in [
        ({"end_seconds": 1.1}, "unclassified"),
        ({"frequency_high_hz": 4000}, "broadband_increase"),
        ({"frequency_low_hz": 600, "frequency_high_hz": 630}, "narrowband"),
    ]:
        event = EVENT.model_copy(update=changes | {"original_audio": "is broken"})
        out = show(tmp_path, events=(event,)).events[0]
        assert out.acoustic_pattern == expected
        assert not out.possible_causes and not out.original_audio


def test_from_localization(tmp_path):
    from pulsecheck_dsp.config import FeatureConfig
    from pulsecheck_ml.localization import events

    heatmap = np.zeros((64, 311), dtype="f")
    heatmap[1, 15:25] = 20
    regions = [
        Region(**{k: v for k, v in e.items() if k != "duration_seconds"})
        for e in events(heatmap, FeatureConfig(), 10)
    ]
    source = np.zeros(160000, dtype="f")
    baseline = [
        g.Reference.measured(source + i, heatmap * i / 20, "same-frozen-detector")
        for i in range(1, 21)
    ]
    request = g.Request(
        machine_type="fan",
        recording_duration_seconds=10,
        recording_quality="acceptable",
        danger_signs_reported=(),
        events=tuple(regions),
    )
    result = g.present(
        request, source, "same-frozen-detector", baseline, audit_path=tmp_path / "log"
    )
    assert result.events[0].pattern_evidence.peak_z == 20
    assert result.events[0].confidence.baseline_percentile == 95
    assert not result.events[0].possible_causes


def test_catalog_duplicate_and_unrecognized_danger(tmp_path, monkeypatch):
    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text(g.CATALOG.read_text() * 2)
    monkeypatch.setattr(g, "CATALOG", duplicate)
    with pytest.raises(ValueError):
        g.load_catalog()
    with pytest.raises(ValidationError):
        show(tmp_path, danger_signs_reported=("unknown_sign",))
