"""Guarded presentation for measured regions. Never render raw research data as advice."""

import hashlib
import json
import math
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Literal, Self

import numpy as np
import yaml
from numpy.typing import NDArray
from pulsecheck_ml.evaluation.output import Region, StrictModel
from pydantic import Field, StrictBool, TypeAdapter, model_validator

ROOT = Path(__file__).resolve().parents[4]
CATALOG = ROOT / "ml/configs/user_guidance/possible_causes.yaml"
POSSIBLE, ELEVATED, MIN_HEALTHY = 80, 95, 5
Danger = Literal[
    "burning_smell", "smoke", "sparks", "gas_odor", "leaks", "overheating", "electrical_tingling"
]
Hazard = Literal[
    "gas_powered", "pressurized", "high_voltage", "refrigerant", "combustion", "unknown"
]
Machine = Literal["fan", "pump"]
Quality = Literal["acceptable", "noisy", "quiet", "clipped", "inconsistent", "unknown"]
Pattern = Literal["low_frequency_increase", "broadband_increase", "narrowband", "unclassified"]
Tier = Literal["below_threshold", "possible", "elevated"]
Check = Literal[
    "From a distance, look for visible vibration without touching the fan.",
    "Consult the manufacturer's guidance or a qualified technician.",
]
Association = Literal[
    "Often associated with vibration from an unevenly balanced fan.",
    "Can sometimes indicate trapped air in a water system.",
]
DEFER = "Consult the manufacturer's guidance or a qualified technician."
CLOSING = "This sound may have a harmless explanation. " + DEFER
REPEAT = "Repeat the recording under comparable conditions. " + CLOSING
STOP = (
    "Stop using the appliance. Keep away. Disconnect power only if you can do so "
    "without risk. For immediate danger, leave the area and call emergency services. "
    "Otherwise contact a qualified technician."
)
GAS = (
    "Stop using the appliance. Leave the area immediately without operating switches "
    "or unplugging anything. From a safe location call the gas provider or emergency services."
)


class Entry(StrictModel):
    id: str = Field(pattern=r"^(fan|pump)-[a-z]+-[0-9]{3}$")
    version: int = Field(gt=0, strict=True)
    acoustic_pattern: Pattern
    appliance_types: tuple[Machine, ...] = Field(min_length=1)
    safety_tier: Literal["standard", "hazardous_appliance"]
    associated_causes: Association
    suggested_checks: tuple[Check, ...] = Field(min_length=1)
    requires_power_off: StrictBool
    source: str = Field(pattern=r"^https://[^\s]+$")
    review_status: Literal["draft", "reviewed"]
    reviewer: str | None
    review_date: date | None

    @model_validator(mode="after")
    def policy(self) -> Self:
        if self.review_status == "reviewed" and (
            not self.reviewer
            or not self.reviewer.strip()
            or not self.review_date
            or self.review_date > date.today()
        ):
            raise ValueError("Review requires a named human and completed review date")
        if self.requires_power_off:
            raise ValueError("Contact is not supported, even with power disconnected")
        if "pump" in self.appliance_types and self.safety_tier != "hazardous_appliance":
            raise ValueError("Pumps require restricted guidance")
        if self.safety_tier == "hazardous_appliance" and self.suggested_checks != (DEFER,):
            raise ValueError("Restricted guidance allows referral only")
        return self


def load_catalog() -> tuple[Entry, ...]:
    entries = TypeAdapter(tuple[Entry, ...]).validate_python(
        yaml.safe_load(CATALOG.read_text("utf8"))
    )
    if not entries or len({e.id for e in entries}) != len(entries):
        raise ValueError("Missing or duplicate guidance")
    return entries


class Request(StrictModel):
    machine_type: Machine
    recording_duration_seconds: float = Field(gt=0)
    recording_quality: Quality
    danger_signs_reported: tuple[Danger, ...]
    hazards: tuple[Hazard, ...] = ("unknown",)
    events: tuple[Region, ...] = ()

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if any(r.end_seconds > self.recording_duration_seconds for r in self.events):
            raise ValueError("Event extends beyond audio")
        return self


class Reference(StrictModel):
    recording_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    profile: str = Field(min_length=1)
    peak_z: float = Field(ge=0)

    @classmethod
    def measured(
        cls, audio: NDArray[np.float32], heatmap: NDArray[np.float32], profile: str
    ) -> Self:
        """Use the same peak statistic as localization.events on a known healthy clip."""
        if (
            audio.ndim != 1
            or not audio.size
            or not np.isfinite(audio).all()
            or heatmap.ndim != 2
            or not heatmap.size
            or not np.isfinite(heatmap).all()
            or np.any(heatmap < 0)
        ):
            raise ValueError("Invalid recording or heatmap")
        return cls(recording_id=recording_id(audio), profile=profile, peak_z=float(heatmap.max()))


def recording_id(audio: NDArray[np.float32]) -> str:
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Invalid audio")
    return hashlib.sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()


class Baseline(StrictModel):
    baseline_type: Literal["zero_shot", "personalized"]
    reference_recordings: int = Field(ge=0)
    reliability: Literal["standard", "low", "insufficient"]


class Confidence(StrictModel):
    baseline_percentile: float = Field(ge=0, le=100)
    tier: Tier
    wording: str


def confidence(peak_z: float, healthy: Sequence[float]) -> Confidence | None:
    if not all(math.isfinite(s) and s >= 0 for s in (peak_z, *healthy)):
        raise ValueError("Non-finite or negative peak")
    if not len(healthy):
        return None
    rank = 100 * sum(x < peak_z for x in healthy) / len(healthy)
    tier: Tier = "below_threshold"
    if rank >= POSSIBLE:
        tier = "elevated" if rank >= ELEVATED and len(healthy) >= MIN_HEALTHY else "possible"
    text = f"More unusual than {math.floor(rank)}% of your healthy recordings."
    if len(healthy) < MIN_HEALTHY:
        text += " Low reliability with fewer than five healthy recordings."
    return Confidence(baseline_percentile=rank, tier=tier, wording=text)


class Evidence(StrictModel):
    duration_seconds: float = Field(gt=0)
    bandwidth_hz: float = Field(gt=0)
    repetition_rate_hz: None = None
    peak_z: float = Field(ge=0)


def classify(region: Region) -> tuple[Pattern, Evidence]:
    evidence = Evidence(
        duration_seconds=region.duration_seconds,
        bandwidth_hz=region.frequency_high_hz - region.frequency_low_hz,
        peak_z=region.peak_z,
    )
    pattern: Pattern = "unclassified"
    if evidence.duration_seconds >= 0.25:
        if region.frequency_high_hz <= 250:
            pattern = "low_frequency_increase"
        elif evidence.bandwidth_hz >= 2000:
            pattern = "broadband_increase"
        elif evidence.bandwidth_hz <= 150:
            pattern = "narrowband"
    return pattern, evidence


class Cause(StrictModel):
    guidance_id: str
    guidance_version: int
    associated_with: Association
    suggested_checks: tuple[Check, ...]
    requires_power_off: Literal[False] = False


class DisplayEvent(Region):
    event_id: int = Field(gt=0)
    acoustic_pattern: Pattern
    pattern_evidence: Evidence
    confidence: Confidence
    possible_causes: tuple[Cause, ...]


class Reliability(StrictModel):
    status: Literal["experimental"] = "experimental"
    note: Literal["Detection performance for this appliance type has not been validated."] = (
        "Detection performance for this appliance type has not been validated."
    )


Status = Literal[
    "danger_signs_reported",
    "recording_quality_insufficient",
    "insufficient_baseline_information",
    "no_significant_acoustic_deviation_detected",
    "unusual_acoustic_activity_detected",
    "multiple_unusual_acoustic_events_detected",
    "inconclusive_analysis",
]


class Result(StrictModel):
    machine_type: Machine
    recording_duration_seconds: float = Field(gt=0)
    analysis_status: Status
    recording_quality: Quality
    baseline: Baseline
    system_reliability: Reliability = Reliability()
    danger_signs_reported: tuple[Danger, ...]
    events: tuple[DisplayEvent, ...]
    closing_guidance: str
    diagnostic_limitations: tuple[str, ...] = (
        "Acoustic deviations do not establish mechanical failure.",
        "Audio cannot determine whether an appliance can be operated safely.",
    )


def present(
    request: Request,
    audio: NDArray[np.float32],
    profile: str,
    healthy: Sequence[Reference],
    *,
    audit_path: Path,
) -> Result:
    """Only this builder is for presentation. Callers supply matched healthy clips only."""
    danger = request.danger_signs_reported
    peaks: dict[str, float] = {}
    if not danger and request.recording_quality == "acceptable":
        current = recording_id(audio)
        for ref in healthy:
            if ref.recording_id == current:
                continue
            if ref.profile != profile or peaks.get(ref.recording_id, ref.peak_z) != ref.peak_z:
                raise ValueError("Mismatched scoring profile or inconsistent reference")
            peaks[ref.recording_id] = ref.peak_z
    n = len(peaks)
    baseline = Baseline(
        baseline_type="personalized" if n else "zero_shot",
        reference_recordings=n,
        reliability="standard" if n >= MIN_HEALTHY else "low" if n else "insufficient",
    )
    displayed: list[DisplayEvent] = []
    closing = REPEAT
    status: Status
    if danger:
        status = "danger_signs_reported"
        closing = GAS if "gas_odor" in danger else STOP
    elif request.recording_quality != "acceptable":
        status = "recording_quality_insufficient"
    elif not n:
        status = "insufficient_baseline_information"
    else:
        restricted = bool(request.hazards) or request.machine_type == "pump"
        entries = () if restricted else load_catalog()
        for i, r in enumerate(request.events, 1):
            c = confidence(r.peak_z, list(peaks.values()))
            if not c or c.tier == "below_threshold":
                continue
            pattern, evidence = classify(r)
            causes = tuple(
                Cause(
                    guidance_id=e.id,
                    guidance_version=e.version,
                    associated_with=e.associated_causes,
                    suggested_checks=e.suggested_checks,
                )
                for e in entries
                if e.review_status == "reviewed"
                and e.safety_tier == "standard"
                and request.machine_type in e.appliance_types
                and pattern == e.acoustic_pattern
                and c.tier == "elevated"
            )
            event = DisplayEvent(
                event_id=i,
                start_seconds=r.start_seconds,
                end_seconds=r.end_seconds,
                frequency_low_hz=r.frequency_low_hz,
                frequency_high_hz=r.frequency_high_hz,
                peak_z=r.peak_z,
                acoustic_pattern=pattern,
                pattern_evidence=evidence,
                confidence=c,
                possible_causes=causes,
                original_audio=f"event_{i:02d}_original.wav"
                if r.original_audio == f"event_{i:02d}_original.wav"
                else None,
                enhanced_audio=f"event_{i:02d}_enhanced.wav"
                if r.enhanced_audio == f"event_{i:02d}_enhanced.wav"
                else None,
            )
            if causes:
                with audit_path.open("a", encoding="utf8") as log:
                    log.write(json.dumps(event.model_dump(mode="json")) + "\n")
            displayed.append(event)
        if len(displayed) > 1:
            status = "multiple_unusual_acoustic_events_detected"
        elif displayed:
            status = "unusual_acoustic_activity_detected"
        elif n < MIN_HEALTHY:
            status = "inconclusive_analysis"
        else:
            status = "no_significant_acoustic_deviation_detected"
        if displayed and all(e.possible_causes for e in displayed):
            closing = CLOSING
    return Result(
        machine_type=request.machine_type,
        recording_duration_seconds=request.recording_duration_seconds,
        analysis_status=status,
        recording_quality=request.recording_quality,
        baseline=baseline,
        danger_signs_reported=danger,
        events=tuple(displayed),
        closing_guidance=closing,
    )
