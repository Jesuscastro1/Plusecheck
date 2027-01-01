"""Inspect official MIMII metadata; downloads require an explicit bounded request."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import random
import shutil
import stat
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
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


class RangeReader(io.RawIOBase):
    """Seekable read-only view of a remote file using HTTP Range requests."""

    def __init__(self, url: str, size: int) -> None:
        super().__init__()
        self.url, self.size, self.position, self.requested = url, size, 0, 0
        self.window_start, self.window = 0, b""

    def prefetch(self, start: int, length: int) -> None:
        """Fetch one exact byte window so a member costs a single request, no overfetch."""
        length = min(length, self.size - start)
        self.window = self._get(start, length)
        self.window_start = start

    def _get(self, start: int, count: int, attempts: int = 8) -> bytes:
        end = start + count - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise ValueError("Server ignored the byte-range request")
                    data: bytes = response.read()
                break
            except urllib.error.HTTPError as error:
                # Zenodo rate-limits bursts (429); back off politely, honour Retry-After.
                if error.code not in {429, 500, 502, 503, 504} or attempt == attempts - 1:
                    raise
                retry_after = error.headers.get("Retry-After", "")
                delay = (
                    float(retry_after) if retry_after.isdigit() else min(120.0, 5.0 * 2**attempt)
                )
                time.sleep(delay)
            except (OSError, http.client.HTTPException):
                # OSError covers URLError, timeouts, resets and TLS drops, also mid-read.
                if attempt == attempts - 1:
                    raise
                time.sleep(min(120.0, 5.0 * 2**attempt))
        if len(data) != count:
            raise ValueError("Short byte-range response")
        self.requested += count
        return data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.position, 2: self.size}[whence]
        self.position = max(0, base + offset)
        return self.position

    def readinto(self, buffer: Any) -> int:
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        offset = self.position - self.window_start
        if 0 <= offset and offset + count <= len(self.window):
            data = self.window[offset : offset + count]
        else:
            data = self._get(self.position, count)
        buffer[:count] = data
        self.position += count
        return count


class MemberFetcher:
    """Extract ZIP members in parallel; each thread owns its own range connection."""

    def __init__(self, url: str, size: int, destination: Path) -> None:
        self.url, self.size, self.destination = url, size, destination
        self.local = threading.local()
        self.readers: list[RangeReader] = []
        self.lock = threading.Lock()

    def fetch(self, member: zipfile.ZipInfo) -> tuple[str, dict[str, Any]]:
        name = PurePosixPath(member.filename)
        if name.is_absolute() or ".." in name.parts or ":" in str(name):
            raise ValueError("Unsafe ZIP member")
        target = (self.destination / str(name)).resolve()
        if not target.is_relative_to(self.destination):
            raise ValueError("ZIP member escapes root")
        if not target.exists():  # resumable: CRC was verified when first written
            if not hasattr(self.local, "archive"):
                reader = RangeReader(self.url, self.size)
                with self.lock:
                    self.readers.append(reader)
                self.local.reader = reader
                self.local.archive = zipfile.ZipFile(io.BufferedReader(reader))
            target.parent.mkdir(parents=True, exist_ok=True)
            # Local header (30 B + name + extra, extra assumed < 1 KiB) plus data.
            span = 30 + len(member.filename.encode()) + 1024 + member.compress_size
            self.local.reader.prefetch(member.header_offset, span)
            partial = target.with_suffix(".part")
            with self.local.archive.open(member) as source, partial.open("wb") as output:
                shutil.copyfileobj(source, output)  # raises BadZipFile on CRC mismatch
            partial.replace(target)
        return member.filename, {"crc32": member.CRC, "sha256": checksum(target)}


def select_members(
    members: list[zipfile.ZipInfo],
    machine_ids: list[str],
    normal_per_id: int,
    abnormal_per_id: int,
    seed: int,
) -> list[zipfile.ZipInfo]:
    """Deterministic per-ID sample of WAV members, independent of archive order."""
    chosen: list[zipfile.ZipInfo] = []
    for machine_id in machine_ids:
        for label, limit in (("normal", normal_per_id), ("abnormal", abnormal_per_id)):
            pool = sorted(
                (
                    m
                    for m in members
                    if m.filename.endswith(".wav")
                    and PurePosixPath(m.filename).parts[1:3] == (machine_id, label)
                ),
                key=lambda m: m.filename,
            )
            if len(pool) < limit:
                raise ValueError(f"Only {len(pool)} {label} files for {machine_id}")
            chosen.extend(
                sorted(
                    random.Random(f"{seed}:{machine_id}:{label}").sample(pool, limit),
                    key=lambda m: m.filename,
                )
            )
    return chosen


def download_subset(
    metadata: dict[str, Any],
    root: Path,
    max_bytes: int,
    machine_ids: list[str],
    normal_per_id: int,
    abnormal_per_id: int,
    seed: int,
    workers: int = 4,
) -> dict[str, Any]:
    """Fetch only selected archive members; zipfile verifies each member's CRC-32.

    The whole-archive MD5 cannot be checked without the whole archive, so provenance
    records each member's CRC and the SHA-256 of every extracted file instead.
    """
    root.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        **metadata,
        "subset": {
            "machine_ids": machine_ids,
            "normal_per_id": normal_per_id,
            "abnormal_per_id": abnormal_per_id,
            "seed": seed,
            "archives": {},
        },
    }
    plans = []
    for entry in metadata["files"]:
        url = entry["links"]["self"]
        if not url.startswith(RECORD + "/files/"):
            raise ValueError("Unexpected download origin")
        reader = RangeReader(url, int(entry["size"]))
        archive = zipfile.ZipFile(io.BufferedReader(reader, buffer_size=1 << 20))
        chosen = select_members(
            archive.infolist(), machine_ids, normal_per_id, abnormal_per_id, seed
        )
        plans.append((entry, reader, archive, chosen))
    # Budget only what is actually missing locally; existing clips are reused.
    total = sum(
        m.compress_size
        for entry, _, _, chosen in plans
        for m in chosen
        if not (root / Path(entry["key"]).stem / m.filename).exists()
    )
    if total > max_bytes:
        raise ValueError(f"Subset is {total} bytes, above explicit budget {max_bytes}")
    if shutil.disk_usage(root).free < total * 3:
        raise ValueError("Insufficient disk space for the selected subset")
    for entry, reader, _archive, chosen in plans:
        destination = (root / Path(entry["key"]).stem).resolve()
        url, size = reader.url, reader.size
        fetcher = MemberFetcher(url, size, destination)
        # Zenodo throttles each connection (~0.5 MB/s) and rate-limits bursts; stay at 4.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            files = dict(pool.map(fetcher.fetch, chosen))
        record["subset"]["archives"][entry["key"]] = {
            "members": len(chosen),
            "compressed_bytes": sum(m.compress_size for m in chosen),
            "bytes_requested": reader.requested + sum(r.requested for r in fetcher.readers),
            "files": files,
        }
    return merge_provenance(root / "provenance.json", record)


def merge_provenance(path: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Union new subset files into existing provenance so earlier requests are kept."""
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        requests = previous["subset"].get("requests") or [
            {k: v for k, v in previous["subset"].items() if k not in {"archives", "requests"}}
        ]
        for key, info in previous["subset"]["archives"].items():
            merged = record["subset"]["archives"].setdefault(key, {"files": {}})
            for name, hashes in info["files"].items():
                if name in merged["files"] and merged["files"][name] != hashes:
                    raise ValueError(f"Provenance conflict for {name}")
                merged["files"].setdefault(name, hashes)
            merged["members"] = len(merged["files"])
    else:
        requests = []
    current = {k: v for k, v in record["subset"].items() if k not in {"archives", "requests"}}
    record["subset"]["requests"] = [*requests, current]
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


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
    provenance = root / "provenance.json"
    if provenance.exists() and json.loads(provenance.read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"{provenance} describes another download. Choose a different --root.")
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < total * 5:
        raise ValueError("Insufficient space for archives plus extraction budget (5x compressed)")
    provenance.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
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
    parser.add_argument(
        "--subset", action="store_true", help="Range-download only a deterministic sample"
    )
    parser.add_argument("--ids", nargs="+", default=["id_00", "id_02", "id_06"])
    parser.add_argument("--normal-per-id", type=int, default=300)
    parser.add_argument("--abnormal-per-id", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.max_download_gb < 1000:
        parser.error("Download budget must be positive and below 1000 GB")
    metadata = inspect_metadata(args.machines, args.snr)
    print(json.dumps(metadata, indent=2))
    print("License: CC BY-SA 4.0; retain attribution and dataset terms. Code MIT does not apply.")
    if args.download and args.subset:
        record = download_subset(
            metadata,
            args.root,
            int(args.max_download_gb * 1e9),
            args.ids,
            args.normal_per_id,
            args.abnormal_per_id,
            args.seed,
        )
        for key, info in record["subset"]["archives"].items():
            print(key, info["members"], "files", info["bytes_requested"], "bytes requested")
    elif args.download:
        download(metadata, args.root, int(args.max_download_gb * 1e9))


if __name__ == "__main__":
    main()
