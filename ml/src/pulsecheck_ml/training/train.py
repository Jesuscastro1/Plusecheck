"""Train one model family from an explicitly split manifest; never download data implicitly."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.pipeline import features_from_wav
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.data.dataset import PatchDataset, Standardization, fit_standardization
from pulsecheck_ml.data.download import checksum
from pulsecheck_ml.data.manifest import Recording, read_manifest, resolve_recording
from pulsecheck_ml.data.splits import assert_no_leakage
from pulsecheck_ml.evaluation.metrics import grouped_metrics
from pulsecheck_ml.evaluation.report import write_report
from pulsecheck_ml.models.conv_ae import ConvAutoencoder
from pulsecheck_ml.training.loop import prepare_device, seed_everything, train_model
from pydantic import BaseModel, ConfigDict, Field


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    epochs: int = Field(default=50, ge=1)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=0.001, gt=0, le=1)
    patience: int = Field(default=7, ge=1)
    device: str = Field(default="cpu", pattern=r"^(cpu|cuda(:\d+)?)$")
    gpu_memory_fraction: float = Field(default=0.2, gt=0, le=0.5)
    gpu_duty_cycle: float = Field(default=0.4, gt=0, le=1)
    init_checkpoint: Path | None = None  # fine-tune from these weights (same architecture)
    model_channels: list[int] = Field(default=[8, 4], min_length=1, max_length=4)
    threads: int = Field(default=2, ge=1, le=32)
    features: Path
    manifest: Path
    audio_root: Path
    output: Path


def score_recording(
    model: ConvAutoencoder, path: Path, features: FeatureConfig, stats: Standardization
) -> float:
    device = next(model.parameters()).device
    values, _ = patches(
        stats.apply(features_from_wav(path, features)), features.patch_frames, features.patch_hop
    )
    batch = torch.from_numpy(values).unsqueeze(1).to(device)
    with torch.inference_mode():
        return float((model(batch) - batch).square().mean())


def run_training(config: TrainingConfig, machine: str) -> Path:
    features = FeatureConfig.model_validate(
        yaml.safe_load(config.features.read_text(encoding="utf-8"))
    )
    all_rows = read_manifest(config.manifest)
    assert_no_leakage(all_rows)
    rows = [row for row in all_rows if row.machine_type == machine]
    by_split: dict[str, list[Recording]] = {
        name: [row for row in rows if row.split == name]
        for name in ("train", "validation", "test_seen", "test_unseen")
    }
    if any(not group for group in by_split.values()):
        raise ValueError("Every split must have recordings for the requested machine")
    # Detect changed or substituted source files before fitting any statistics.
    for row in rows:
        if checksum(resolve_recording(config.audio_root, row)) != row.source_sha256:
            raise ValueError(f"Recording changed since manifest creation: {row.path}")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = config.output / f"{stamp}_{machine}_{features.fingerprint()}"
    output.mkdir(parents=True, exist_ok=False)
    seed_everything(config.seed, config.threads)
    device = prepare_device(config.device, config.gpu_memory_fraction)
    stats = fit_standardization(by_split["train"], config.audio_root, features)
    training = PatchDataset(by_split["train"], config.audio_root, features, stats)
    validation = PatchDataset(by_split["validation"], config.audio_root, features, stats)
    model, history = train_model(
        training,
        validation,
        output,
        seed=config.seed,
        threads=config.threads,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        epochs=config.epochs,
        patience=config.patience,
        channels=config.model_channels,
        init_weights=(
            torch.load(config.init_checkpoint, map_location="cpu", weights_only=True)
            if config.init_checkpoint
            else None
        ),
        device=device,
        duty_cycle=config.gpu_duty_cycle if device.type == "cuda" else 1.0,
    )
    scored = [
        {
            **asdict(row),
            "score": score_recording(
                model, resolve_recording(config.audio_root, row), features, stats
            ),
        }
        for row in rows
        if row.split.startswith("test_")
    ]
    normal_scores = [
        score_recording(model, resolve_recording(config.audio_root, row), features, stats)
        for row in by_split["train"]
    ]
    payload: dict[str, Any] = {
        "research_only": True,
        "model": f"conv_ae_{machine}",
        "training_config": config.model_dump(mode="json"),
        "feature_config": features.model_dump(),
        "feature_hash": features.fingerprint(),
        "normalization": {
            "mean": stats.mean.tolist(),
            "std": stats.std.tolist(),
            "fit_split": "train_normal_only",
        },
        "training_normal_error": {
            "mean": float(np.mean(normal_scores)),
            "std": float(np.std(normal_scores)),
        },
        "manifest_sha256": checksum(config.manifest),
        "init_checkpoint_sha256": (
            checksum(config.init_checkpoint) if config.init_checkpoint else None
        ),
        "torch_version": torch.__version__,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_gpu_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        ),
        "history": history,
        "metrics": grouped_metrics(scored),
        "split_counts": {name: len(group) for name, group in by_split.items()},
        "dataset_licenses": {"MIMII": "CC-BY-SA-4.0"},
        "deployment_ready": False,
    }
    write_report(output, payload, scored)
    (output / "feature-config.json").write_text(
        json.dumps(features.model_dump(), indent=2), encoding="utf-8"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ml/configs/baseline_ae.yaml"))
    parser.add_argument("--machine", choices=["fan", "pump"], required=True)
    parser.add_argument("--manifest", type=Path, help="Use this split file instead of the config's")
    args = parser.parse_args()
    config = TrainingConfig.model_validate(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    if args.manifest:
        config = config.model_copy(update={"manifest": args.manifest})
    print(run_training(config, args.machine))


if __name__ == "__main__":
    main()
