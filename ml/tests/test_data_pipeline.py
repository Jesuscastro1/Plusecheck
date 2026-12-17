import zipfile
from dataclasses import replace
from pathlib import Path

import pytest
from pulsecheck_ml.data.download import download, safe_extract
from pulsecheck_ml.data.manifest import Recording, read_manifest, resolve_recording, write_manifest
from pulsecheck_ml.data.splits import assert_no_leakage, split_recordings
from pulsecheck_ml.evaluation.metrics import binary_metrics


def sample_rows() -> list[Recording]:
    return [
        Recording(
            f"{machine}/{unit}/{index}.wav",
            "MIMII",
            machine,
            unit,
            "normal" if index < 10 else "abnormal",
            "original",
            6,
            10,
            16000,
            f"{machine}-{unit}-{index}",
        )
        for machine in ("fan", "pump")
        for unit in ("id_00", "id_02", "id_04")
        for index in range(12)
    ]


def test_split_determinism_and_unseen_identity_isolation(tmp_path: Path) -> None:
    rows = sample_rows()
    splits = split_recordings(rows)
    assert splits == split_recordings(list(reversed(rows)))
    assert len(splits) == len(rows)
    assert_no_leakage(splits)
    for row in splits:
        assert (row.machine_id == "id_04") == (row.split == "test_unseen")
        if row.split in {"train", "validation"}:
            assert row.label == "normal"
    target = tmp_path / "manifest.csv"
    write_manifest(splits, target)
    assert read_manifest(target) == splits


def test_duplicate_content_and_id_leakage_rejected() -> None:
    splits = split_recordings(sample_rows())
    with pytest.raises(ValueError, match="Duplicate"):
        assert_no_leakage([*splits, replace(splits[0], path="duplicate.wav")])
    unseen = next(row for row in splits if row.split == "test_unseen")
    with pytest.raises(ValueError, match="identity"):
        assert_no_leakage([replace(row, split="train") if row == unseen else row for row in splits])


@pytest.mark.parametrize(
    "name", ["../escape.wav", "C:/escape.wav", "/escape.wav", "..\\escape.wav"]
)
def test_zip_traversal_rejected(tmp_path: Path, name: str) -> None:
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(name, "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract(archive, tmp_path / "extracted", 100)


def test_budget_checked_before_network_or_writes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="budget"):
        download({"files": [{"size": 6_000_000_000}]}, tmp_path / "data", 5_000_000_000)
    assert not (tmp_path / "data").exists()


def test_manifest_cannot_escape_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        resolve_recording(tmp_path, replace(sample_rows()[0], path="../private.wav"))


def test_metrics_handle_perfect_and_single_class_inputs() -> None:
    perfect = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert perfect["roc_auc"] == perfect["pauc_0_1"] == perfect["average_precision"] == 1
    assert binary_metrics([0, 0], [0.1, 0.2])["roc_auc"] is None
