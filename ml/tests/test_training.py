import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_ml.data.dataset import fit_standardization
from pulsecheck_ml.data.manifest import Recording, build_manifest, write_manifest
from pulsecheck_ml.data.splits import split_recordings
from pulsecheck_ml.training.train import TrainingConfig, run_training


def _synthetic(tmp_path: Path) -> tuple[list[Recording], Path, Path]:
    # Generated tones exercise code only; these are not real diagnostic performance evidence.
    for unit in ("id_00", "id_02"):
        for index in range(7):
            label = "normal" if index < 5 else "abnormal"
            path = tmp_path / "audio" / "fan" / unit / label / f"{index}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            frequency = 200 + index * 3 + (70 if unit == "id_02" else 0)
            samples = np.sin(np.arange(80000) * 2 * np.pi * frequency / 16000) * 0.1
            sf.write(path, samples, 16000, subtype="PCM_16")
    rows = split_recordings(build_manifest(tmp_path / "audio"))
    manifest = tmp_path / "splits.csv"
    write_manifest(rows, manifest)
    feature_path = tmp_path / "features.yaml"
    feature_path.write_text(yaml.safe_dump(FeatureConfig().model_dump()))
    return rows, manifest, feature_path


def test_synthetic_training_reproduces_and_saves_evidence(tmp_path: Path) -> None:
    rows, manifest, feature_path = _synthetic(tmp_path)
    config = TrainingConfig(
        epochs=1,
        batch_size=8,
        features=feature_path,
        manifest=manifest,
        audio_root=tmp_path / "audio",
        output=tmp_path / "runs",
    )
    first = run_training(config, "fan")
    second = run_training(config, "fan")
    a, b = [json.loads((path / "results.json").read_text()) for path in (first, second)]
    assert a["history"] == b["history"]
    assert a["metrics"] == b["metrics"]
    assert a["normalization"]["fit_split"] == "train_normal_only"
    assert not a["deployment_ready"]
    assert (first / "best.pt").is_file()
    assert (first / "score-histogram.png").is_file()
    with pytest.raises(ValueError, match="training-normal"):
        fit_standardization(
            [replace(rows[0], split="test_seen")], tmp_path / "audio", FeatureConfig()
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA build/GPU not present")
def test_gpu_training_is_capped_and_reproducible(tmp_path: Path) -> None:
    _, manifest, feature_path = _synthetic(tmp_path)
    config = TrainingConfig(
        epochs=1,
        batch_size=8,
        device="cuda",
        gpu_memory_fraction=0.2,
        gpu_duty_cycle=0.5,
        features=feature_path,
        manifest=manifest,
        audio_root=tmp_path / "audio",
        output=tmp_path / "runs",
    )
    first, second = run_training(config, "fan"), run_training(config, "fan")
    a, b = [json.loads((path / "results.json").read_text()) for path in (first, second)]
    assert a["device"].startswith("cuda")
    assert a["history"] == b["history"]
    total = torch.cuda.get_device_properties(0).total_memory
    assert a["peak_gpu_memory_bytes"] < 0.2 * total


def test_gpu_settings_are_bounded() -> None:
    with pytest.raises(ValueError):
        TrainingConfig(
            gpu_memory_fraction=0.9,
            features=Path("f"),
            manifest=Path("m"),
            audio_root=Path("a"),
            output=Path("o"),
        )


def test_autoencoder_widths_preserve_shape() -> None:
    from pulsecheck_ml.models.conv_ae import ConvAutoencoder

    batch = torch.zeros(2, 1, 64, 32)
    assert ConvAutoencoder()(batch).shape == batch.shape
    assert ConvAutoencoder([32, 64, 8])(batch).shape == batch.shape
    assert sum(p.numel() for p in ConvAutoencoder().parameters()) == 1021
    with pytest.raises(ValueError):
        ConvAutoencoder([])


def test_evaluate_run_rescores_checkpoint_per_id_and_split(tmp_path: Path) -> None:
    from pulsecheck_ml.evaluation.evaluate import evaluate_run

    _, manifest, feature_path = _synthetic(tmp_path)
    config = TrainingConfig(
        epochs=1,
        batch_size=8,
        features=feature_path,
        manifest=manifest,
        audio_root=tmp_path / "audio",
        output=tmp_path / "runs",
    )
    run = run_training(config, "fan")
    report = evaluate_run(run, manifest, tmp_path / "audio", tolerance=1e-5)
    assert report["max_relative_drift_vs_scores_json"] <= 1e-5
    keys = {(row["machine_id"], row["split"]) for row in report["rows"]}
    assert keys == {("id_00", "test_seen"), ("id_02", "test_unseen")}
    other = tmp_path / "other.csv"
    other.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="Manifest differs"):
        evaluate_run(run, other, tmp_path / "audio", tolerance=1e-5)


def test_fine_tune_from_checkpoint_records_provenance(tmp_path: Path) -> None:
    _, manifest, feature_path = _synthetic(tmp_path)
    base = TrainingConfig(
        epochs=1,
        batch_size=8,
        model_channels=[16, 32, 8],
        features=feature_path,
        manifest=manifest,
        audio_root=tmp_path / "audio",
        output=tmp_path / "runs",
    )
    first = run_training(base, "fan")
    tuned = run_training(base.model_copy(update={"init_checkpoint": first / "best.pt"}), "fan")
    result = json.loads((tuned / "results.json").read_text())
    assert result["init_checkpoint_sha256"]
    wrong = base.model_copy(update={"init_checkpoint": first / "best.pt", "model_channels": [8, 4]})
    with pytest.raises(RuntimeError):
        run_training(wrong, "fan")


def test_evaluate_on_verified_extension_only(tmp_path: Path) -> None:
    from dataclasses import replace as _replace

    from pulsecheck_ml.data.manifest import read_manifest
    from pulsecheck_ml.evaluation.evaluate import evaluate_run

    _, manifest, feature_path = _synthetic(tmp_path)
    config = TrainingConfig(
        epochs=1,
        batch_size=8,
        features=feature_path,
        manifest=manifest,
        audio_root=tmp_path / "audio",
        output=tmp_path / "runs",
    )
    run = run_training(config, "fan")
    rows = read_manifest(manifest)
    extended = tmp_path / "extended.csv"
    write_manifest(rows, extended)
    # Identical assignments, different bytes (newline) -> accepted only via trained manifest.
    extended.write_text(extended.read_text() + "\n")
    report = evaluate_run(run, extended, tmp_path / "audio", 1e-5, manifest, True)
    assert report["test_set"] == "original"
    train_row = next(r for r in rows if r.split == "train")
    moved = [(_replace(r, split="test_seen") if r == train_row else r) for r in rows]
    leaky = tmp_path / "leaky.csv"
    write_manifest(moved, leaky)
    with pytest.raises(ValueError, match="changes an assignment"):
        evaluate_run(run, leaky, tmp_path / "audio", 1e-5, manifest)


def test_evaluate_cli_scores_extension_with_new_clips(tmp_path: Path, monkeypatch, capsys) -> None:
    import sys

    from pulsecheck_ml.data.download import checksum
    from pulsecheck_ml.data.manifest import read_manifest
    from pulsecheck_ml.evaluation import evaluate

    _, manifest, feature_path = _synthetic(tmp_path)
    audio_root = tmp_path / "audio"
    config = TrainingConfig(
        epochs=1,
        batch_size=8,
        features=feature_path,
        manifest=manifest,
        audio_root=audio_root,
        output=tmp_path / "runs",
    )
    run = run_training(config, "fan")
    rows = read_manifest(manifest)
    test_row = next(r for r in rows if r.split == "test_seen")
    new_path = str(Path(test_row.path).with_name("new-clip.wav").as_posix())
    samples, rate = sf.read(audio_root / test_row.path, dtype="float32")
    sf.write(audio_root / new_path, samples * 0.5, rate)
    added = replace(test_row, path=new_path, source_sha256=checksum(audio_root / new_path))
    extended = tmp_path / "extended.csv"
    write_manifest([*rows, added], extended)

    def cli(*flags: str) -> dict:
        command = ["evaluate", str(run), "--manifest", str(extended), "--audio-root"]
        monkeypatch.setattr(sys, "argv", [*command, str(audio_root), *flags])
        evaluate.main()
        return json.loads(capsys.readouterr().out)[0]

    trained = ["--trained-manifest", str(manifest)]
    assert cli(*trained)["clips_without_stored_score"] == 1
    assert cli(*trained, "--original-test-only")["clips_without_stored_score"] == 0
    for flags in ([], ["--original-test-only"]):
        with pytest.raises(SystemExit):
            cli(*flags)
        assert "--trained-manifest" in capsys.readouterr().err
    scores = json.loads((run / "scores.json").read_text())
    (run / "scores.json").write_text(json.dumps(scores[1:]))
    with pytest.raises(ValueError, match="missing recordings"):
        evaluate.evaluate_run(run, extended, audio_root, 1e-5, manifest)
