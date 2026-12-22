import pytest
from pulsecheck_ml.evaluation.output import Analysis, Region


def test_analysis():
    fields = dict(machine_type="pump", recording_duration_seconds=10, baseline_type="source")
    for reason in ["noisy", "quiet", "clipped", "inconsistent", "unknown"]:
        result = Analysis(**fields, recording_quality=reason)
        assert result.analysis_status == "recording_quality_insufficient"
        with pytest.raises(ValueError):
            Analysis(**fields, recording_quality=reason, anomaly_score=0.8)
    fields["recording_quality"] = "acceptable"
    assert Analysis(**fields, anomaly_score=0.8).analysis_status == "inconclusive_analysis"
    event = Region(
        start_seconds=2, end_seconds=3, frequency_low_hz=100, frequency_high_hz=300, peak_z=9
    )
    for i, s in enumerate(
        [
            "no_significant_acoustic_deviation_detected",
            "unusual_acoustic_activity_detected",
            "multiple_unusual_acoustic_events_detected",
        ]
    ):
        assert (
            Analysis(
                **fields, anomaly_score=4, decision_validated=True, events=(event,) * i
            ).analysis_status
            == s
        )
    fields["baseline_type"] = "insufficient"
    assert Analysis(**fields).analysis_status == "insufficient_baseline_information"
