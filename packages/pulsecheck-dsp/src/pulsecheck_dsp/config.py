"""Serialized, validated feature contract shared by training and serving."""

import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FeatureConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    sr: int = Field(default=16000, ge=8000, le=192000)
    n_fft: int = Field(default=1024, ge=32)
    hop: int = Field(default=512, ge=1)
    n_mels: int = Field(default=64, ge=4)
    fmin: float = Field(default=20.0, ge=0)
    fmax: float = Field(default=8000.0, gt=0)
    patch_frames: int = Field(default=32, ge=4)
    patch_hop: int = Field(default=16, ge=1)
    epsilon: float = Field(default=1e-10, gt=0)
    gain_db: float = Field(default=0.0, ge=-60, le=60)

    @model_validator(mode="after")
    def validate_geometry(self) -> "FeatureConfig":
        if not self.fmin < self.fmax <= self.sr / 2:
            raise ValueError("Require 0 <= fmin < fmax <= Nyquist")
        if self.hop > self.n_fft or self.patch_hop > self.patch_frames:
            raise ValueError("Hops must not exceed their windows")
        if self.n_mels % 4 or self.patch_frames % 4:
            raise ValueError("Mel bins and patch frames must be divisible by 4 for the autoencoder")
        return self

    def fingerprint(self) -> str:
        payload = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


DEFAULT_FEATURES = FeatureConfig()
