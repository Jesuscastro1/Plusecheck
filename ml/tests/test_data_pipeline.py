import http.client
import ssl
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


def test_subset_selection_is_deterministic_and_per_id() -> None:
    import zipfile as _zip

    from pulsecheck_ml.data.download import select_members

    members = [
        _zip.ZipInfo(f"fan/{mid}/{label}/{i:08d}.wav")
        for mid in ("id_00", "id_02")
        for label in ("normal", "abnormal")
        for i in range(20)
    ]
    first = select_members(members, ["id_00", "id_02"], 5, 2, seed=7)
    again = select_members(list(reversed(members)), ["id_00", "id_02"], 5, 2, seed=7)
    assert [m.filename for m in first] == [m.filename for m in again]
    assert len(first) == 14
    assert sum("/id_02/abnormal/" in m.filename for m in first) == 2
    import pytest

    with pytest.raises(ValueError):
        select_members(members, ["id_00"], 50, 1, seed=7)


def test_range_reader_reads_local_zip_member(tmp_path: Path) -> None:
    import io
    import zipfile as _zip

    from pulsecheck_ml.data import download as module

    archive = tmp_path / "a.zip"
    with _zip.ZipFile(archive, "w") as zipped:
        zipped.writestr("fan/id_00/normal/x.wav", b"abc" * 1000)
    data = archive.read_bytes()

    class Response(io.BytesIO):
        status = 206

    def fake_urlopen(request: object, timeout: float) -> Response:
        start, end = request.headers["Range"].split("=")[1].split("-")  # type: ignore[attr-defined]
        return Response(data[int(start) : int(end) + 1])

    original = module.urllib.request.urlopen
    module.urllib.request.urlopen = fake_urlopen  # type: ignore[assignment]
    try:
        reader = module.RangeReader("https://example.invalid/a.zip", len(data))
        with _zip.ZipFile(io.BufferedReader(reader)) as zipped:
            assert zipped.read("fan/id_00/normal/x.wav") == b"abc" * 1000
    finally:
        module.urllib.request.urlopen = original  # type: ignore[assignment]


def test_merge_provenance_keeps_earlier_files(tmp_path: Path) -> None:
    import json as _json

    from pulsecheck_ml.data.download import merge_provenance

    def record(files: dict[str, dict[str, object]], ids: list[str]) -> dict[str, object]:
        return {
            "subset": {"machine_ids": ids, "archives": {"a.zip": {"files": files, "members": 1}}}
        }

    path = tmp_path / "provenance.json"
    merge_provenance(path, record({"x.wav": {"crc32": 1, "sha256": "a"}}, ["id_06"]))
    merged = merge_provenance(path, record({"y.wav": {"crc32": 2, "sha256": "b"}}, ["id_04"]))
    assert set(merged["subset"]["archives"]["a.zip"]["files"]) == {"x.wav", "y.wav"}
    assert [r["machine_ids"] for r in merged["subset"]["requests"]] == [["id_06"], ["id_04"]]
    assert _json.loads(path.read_text())["subset"]["archives"]["a.zip"]["members"] == 2
    import pytest

    with pytest.raises(ValueError, match="conflict"):
        merge_provenance(path, record({"x.wav": {"crc32": 9, "sha256": "z"}}, ["id_06"]))


def test_extend_splits_preserves_base_and_holdout() -> None:
    from dataclasses import replace as _replace

    from pulsecheck_ml.data.manifest import Recording
    from pulsecheck_ml.data.splits import extend_splits, split_recordings

    def rec(mid: str, label: str, i: int) -> Recording:
        return Recording(
            f"fan/{mid}/{label}/{i}.wav",
            "MIMII",
            "fan",
            mid,
            label,
            "original",
            6,
            10.0,
            16000,
            f"{mid}{label}{i}",
        )

    base_rows = [rec(m, "normal", i) for m in ("id_00", "id_06") for i in range(10)]
    base_rows += [rec(m, "abnormal", i) for m in ("id_00", "id_06") for i in range(3)]
    base = split_recordings(base_rows)
    extra = [rec(m, "normal", i) for m in ("id_00", "id_04", "id_06") for i in range(10, 30)]
    extra += [rec("id_04", "abnormal", i) for i in range(3)]
    result = extend_splits(base_rows + extra, base)
    by_path = {row.path: row.split for row in result}
    assert all(by_path[row.path] == row.split for row in base)
    assert {r.split for r in result if r.machine_id == "id_06"} == {"test_unseen"}
    id00 = [r for r in result if r.machine_id == "id_00" and r.label == "normal"]
    assert sum(r.split == "validation" for r in id00) == 6
    assert sum(r.split == "test_seen" for r in id00) == 6
    import pytest

    with pytest.raises(ValueError, match="missing or changed"):
        extend_splits([_replace(base_rows[0], source_sha256="x"), *base_rows[1:]], base)


def test_manifest_commands_refuse_overwrite(tmp_path: Path, monkeypatch, capsys) -> None:
    import sys

    from pulsecheck_ml.data import manifest as manifest_cli
    from pulsecheck_ml.data import splits as splits_cli

    rows = [
        Recording(
            f"{unit}-{i}.wav",
            "MIMII",
            "fan",
            unit,
            "normal",
            "original",
            6,
            10.0,
            16000,
            unit + str(i),
        )
        for unit in ("id_00", "id_02")
        for i in range(6)
    ]
    source, output = tmp_path / "source.csv", tmp_path / "committed.csv"
    write_manifest(rows, source)
    output.write_text("keep me")
    monkeypatch.setattr(manifest_cli, "build_manifest", lambda *_: rows)
    for module, arguments in (
        (manifest_cli, ["--root", str(tmp_path)]),
        (splits_cli, [str(source)]),
    ):
        output.write_text("keep me")
        command = ["cli", *arguments, "--output", str(output)]
        monkeypatch.setattr(sys, "argv", command)
        with pytest.raises(SystemExit):
            module.main()
        assert "--force" in capsys.readouterr().err
        assert output.read_text() == "keep me"
        monkeypatch.setattr(sys, "argv", [*command, "--force"])
        module.main()
        assert len(read_manifest(output)) == 12


def test_full_download_keeps_other_provenance(tmp_path: Path) -> None:
    import json

    path = tmp_path / "provenance.json"
    path.write_text('{"files": [], "subset": {}}')
    with pytest.raises(ValueError, match="another download"):
        download({"files": []}, tmp_path, 10)
    assert path.read_text() == '{"files": [], "subset": {}}'
    path.write_text('{"files": []}')
    download({"files": []}, tmp_path, 10)  # The same request can resume.
    assert json.loads(path.read_text()) == {"files": []}


@pytest.mark.parametrize(
    "error", [ConnectionResetError(), http.client.IncompleteRead(b"ab"), ssl.SSLEOFError()]
)
def test_range_reader_retries_dropped_reads(monkeypatch, error) -> None:
    from unittest.mock import MagicMock

    from pulsecheck_ml.data import download as module

    response = MagicMock(status=206)
    response.__enter__.return_value = response
    monkeypatch.setattr(module.urllib.request, "urlopen", lambda *_, **__: response)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    response.read.side_effect = [error, error, b"data"]
    assert module.RangeReader("https://example.invalid", 4)._get(0, 4) == b"data"
    response.read.side_effect = [error] * 8
    with pytest.raises(type(error)):
        module.RangeReader("https://example.invalid", 4)._get(0, 4)
