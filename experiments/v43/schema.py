"""Proposed V5 contracts. No labels inferred from filenames or scores."""

from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class Annotation(Strict):
    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)
    low_hz: float = Field(ge=0)
    high_hz: float = Field(gt=0)
    sound_type: str | None = None
    suspected_cause: str | None = None
    confirmed_cause: str | None = None
    maintenance_evidence: str | None = None

    @model_validator(mode="after")
    def valid(self):
        if self.end_s <= self.start_s or self.high_hz <= self.low_hz:
            raise ValueError("Empty annotation")
        if self.confirmed_cause and not self.maintenance_evidence:
            raise ValueError("Document the intervention or inspection")
        return self


class Recording(Strict):
    schema_version: Literal["4.3"]
    recording_id: str = Field(min_length=1)
    machine_id: str = Field(min_length=1)
    family: str = Field(min_length=1)
    session: str | None = None
    device: str | None = None
    manufacturer: str | None = None
    model: str | None = None
    microphone_position: str | None = None
    mode: str | None = None
    load: str | None = None
    environment: str | None = None
    verification: Literal["unknown", "provisional", "verified", "suspected_contamination"]
    label: Literal["healthy", "abnormal"] | None = None
    repair_pair: str | None = None
    repair_phase: Literal["before", "after"] | None = None
    sample_rate: int = Field(gt=0)
    duration_s: float = Field(gt=0)
    events: list[Annotation] | None = None

    @model_validator(mode="after")
    def valid(self):
        if bool(self.repair_pair) != bool(self.repair_phase):
            raise ValueError("Repair pairing requires both ID and phase")
        for event in self.events or []:
            if event.end_s > self.duration_s or event.high_hz > self.sample_rate / 2:
                raise ValueError("Outside recording")
        return self


class Encoder(Protocol):
    def encode(self, frames: np.ndarray) -> np.ndarray: ...


class BagModel(Protocol):
    def predict(self, embeddings: np.ndarray) -> tuple[np.ndarray, float]: ...


class Metric(Protocol):
    def fit_pairs(self, a: np.ndarray, b: np.ndarray, same: np.ndarray) -> None: ...
    def distance(self, references: np.ndarray, query: np.ndarray) -> float: ...


if __name__ == "__main__":
    import json
    from pathlib import Path

    Path("experiments/v43/recording.schema.json").write_text(
        json.dumps(Recording.model_json_schema(), indent=2) + "\n"
    )
