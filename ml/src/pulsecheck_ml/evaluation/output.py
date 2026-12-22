"""Research inference output. Mechanical safety and failure remain unassessed."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class Region(StrictModel):
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    frequency_low_hz: float = Field(ge=0)
    frequency_high_hz: float = Field(le=8000)
    peak_z: float = Field(ge=0)
    original_audio: str | None = None
    enhanced_audio: str | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if self.duration_seconds <= 0 or self.frequency_high_hz <= self.frequency_low_hz:
            raise ValueError("Empty region")
        return self


class Analysis(StrictModel):
    machine_type: Literal["fan", "pump"]
    recording_duration_seconds: float = Field(gt=0)
    recording_quality: Literal["acceptable", "noisy", "quiet", "clipped", "inconsistent", "unknown"]
    baseline_type: Literal["personalized", "source", "insufficient"]
    anomaly_score: float | None = Field(default=None, ge=0)
    score_interpretation: Literal["relative_deviation"] = "relative_deviation"
    events: tuple[Region, ...] = ()
    decision_validated: bool = False

    @model_validator(mode="after")
    def evidence(self) -> Self:
        if self.recording_quality != "acceptable" or self.baseline_type == "insufficient":
            if self.anomaly_score is not None or self.events:
                raise ValueError("Withhold scores and events without reliable evidence")
        if any(e.end_seconds > self.recording_duration_seconds for e in self.events):
            raise ValueError("Region exceeds recording")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def analysis_status(self) -> str:
        if self.recording_quality != "acceptable":
            return "recording_quality_insufficient"
        if self.baseline_type == "insufficient":
            return "insufficient_baseline_information"
        if not self.decision_validated or self.anomaly_score is None:
            return "inconclusive_analysis"
        if not self.events:
            return "no_significant_acoustic_deviation_detected"
        if len(self.events) > 1:
            return "multiple_unusual_acoustic_events_detected"
        return "unusual_acoustic_activity_detected"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def diagnostic_limitations(self) -> str:
        return "Acoustic changes cannot establish mechanical failure or safe operation."
