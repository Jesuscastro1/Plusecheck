"""Inspect official MIMII metadata; downloads require an explicit bounded request."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

RECORD = "https://zenodo.org/api/records/3384388"


def checksum(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path, max_bytes: int) -> None:
    """Preflight every member before extracting; refuse links, traversal and overwrites."""
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        if sum(member.file_size for member in zipped.infolist()) > max_bytes:
            raise ValueError("Archive exceeds extraction budget")
        targets: set[Path] = set()
        for member in zipped.infolist():
            name = PurePosixPath(member.filename.replace("\\", "/"))
            mode = member.external_attr >> 16
            if name.is_absolute() or ".." in name.parts or ":" in str(name) or stat.S_ISLNK(mode):
                raise ValueError("Unsafe ZIP member")
            target = (root / str(name)).resolve()
            if not target.is_relative_to(root) or target in targets:
                raise ValueError("ZIP member escapes root or duplicates a path")
            if target.exists() and not member.is_dir():
                raise ValueError("Refusing to overwrite extracted data")
            targets.add(target)
        for member in zipped.infolist():
            target = root / member.filename.replace("\\", "/")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)


def inspect_metadata(machines: list[str], snr: int) -> dict[str, Any]:
    with urllib.request.urlopen(RECORD, timeout=30) as response:
        metadata: dict[str, Any] = json.load(response)
    license_id = metadata["metadata"]["license"]["id"]
    if license_id != "cc-by-sa-4.0":
        raise ValueError("Unexpected dataset license; review before downloading")
    wanted = {f"{snr}_dB_{machine}.zip" for machine in machines}
    files = [entry for entry in metadata["files"] if entry["key"] in wanted]
    if {entry["key"] for entry in files} != wanted:
        raise ValueError("Requested archives missing from official metadata")
    return {"record": RECORD, "license": license_id, "files": files}


def download(metadata: dict[str, Any], root: Path, max_bytes: int) -> None:
    files = metadata["files"]
    total = sum(int(entry["size"]) for entry in files)
    if total > max_bytes:
        raise ValueError(
            f"Download is {total} bytes, above explicit budget {max_bytes}; approval needed"
        )
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < total * 5:
        raise ValueError("Insufficient space for archives plus extraction budget (5x compressed)")
    (root / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for entry in files:
        name = entry["key"]
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Unsafe archive filename")
        url = entry["links"]["self"]
        if not url.startswith(RECORD + "/files/"):
            raise ValueError("Unexpected download origin")
        path = root / name
        expected_size = int(entry["size"])
        algorithm, expected_hash = entry["checksum"].split(":", 1)
        if algorithm not in {"md5", "sha256"}:
            raise ValueError("Unsupported published checksum algorithm")
        if not path.exists():
            temporary = path.with_suffix(".part")
            received = 0
            with urllib.request.urlopen(url, timeout=60) as source, temporary.open("wb") as output:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    received += len(block)
                    if received > expected_size:
                        raise ValueError("Server exceeded the declared archive size")
                    output.write(block)
            if received != expected_size or checksum(temporary, algorithm) != expected_hash:
                raise ValueError("Downloaded archive size/checksum mismatch")
            temporary.replace(path)
        if path.stat().st_size != expected_size or checksum(path, algorithm) != expected_hash:
            raise ValueError("Cached archive size/checksum mismatch")
        destination = root / path.stem
        if destination.exists():
            raise ValueError("Extraction directory exists; inspect it before retrying")
        safe_extract(path, destination, expected_size * 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machines", nargs="+", choices=["fan", "pump"], default=["fan", "pump"])
    parser.add_argument("--snr", type=int, choices=[-6, 0, 6], default=6)
    parser.add_argument("--root", type=Path, default=Path("ml/data/raw/mimii"))
    parser.add_argument(
        "--download", action="store_true", help="Without this flag, only inspect metadata"
    )
    parser.add_argument("--max-download-gb", type=float, default=5.0)
    args = parser.parse_args()
    if not 0 < args.max_download_gb < 1000:
        parser.error("Download budget must be positive and below 1000 GB")
    metadata = inspect_metadata(args.machines, args.snr)
    print(json.dumps(metadata, indent=2))
    print("License: CC BY-SA 4.0; retain attribution and dataset terms. Code MIT does not apply.")
    if args.download:
        download(metadata, args.root, int(args.max_download_gb * 1e9))


if __name__ == "__main__":
    main()
