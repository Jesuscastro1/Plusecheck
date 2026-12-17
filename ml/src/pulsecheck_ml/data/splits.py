"""File-disjoint seen-unit evaluation plus strictly held-out machine identities."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

from pulsecheck_ml.data.manifest import Recording, read_manifest, write_manifest


def assert_no_leakage(rows: list[Recording]) -> None:
    paths: set[str] = set()
    hashes: set[str] = set()
    held_out = {row.identity for row in rows if row.split == "test_unseen"}
    for row in rows:
        if row.path in paths or row.source_sha256 in hashes:
            raise ValueError("Duplicate recording path/content: leakage risk")
        paths.add(row.path)
        hashes.add(row.source_sha256)
        if row.label not in {"normal", "abnormal"}:
            raise ValueError("Unknown class label")
        if row.split not in {"train", "validation", "test_seen", "test_unseen"}:
            raise ValueError("Unassigned or unknown split")
        if row.split in {"train", "validation"} and row.label != "normal":
            raise ValueError("Only normal recordings can train or validate")
        if row.identity in held_out and row.split != "test_unseen":
            raise ValueError("Held-out machine identity leaked into development")


def split_recordings(rows: list[Recording], seed: int = 42) -> list[Recording]:
    groups = sorted({(row.dataset, row.machine_type) for row in rows})
    if not groups:
        raise ValueError("No recordings to split")
    result: list[Recording] = []
    for dataset, machine in groups:
        subset = [row for row in rows if (row.dataset, row.machine_type) == (dataset, machine)]
        ids = sorted({row.machine_id for row in subset})
        if len(ids) < 2:
            raise ValueError("Need at least two machine IDs per type for held-out evaluation")
        heldout = ids[-1]
        for machine_id in ids:
            unit = [row for row in subset if row.machine_id == machine_id]
            if machine_id == heldout:
                result.extend(replace(row, split="test_unseen") for row in unit)
                continue
            normal = sorted(
                (row for row in unit if row.label == "normal"),
                key=lambda row: hashlib.sha256(f"{seed}:{row.source_sha256}".encode()).digest(),
            )
            if len(normal) < 5:
                raise ValueError("Need at least five normal files per development machine")
            count = max(1, int(len(normal) * 0.2))
            for index, row in enumerate(normal):
                split = (
                    "validation" if index < count else "test_seen" if index < count * 2 else "train"
                )
                result.append(replace(row, split=split))
            result.extend(
                replace(row, split="test_seen") for row in unit if row.label == "abnormal"
            )
    assert_no_leakage(result)
    if len(result) != len(rows):
        raise ValueError("Unrecognized labels or dropped recordings")
    return sorted(result, key=lambda row: row.path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    write_manifest(split_recordings(read_manifest(args.manifest), args.seed), args.output)


if __name__ == "__main__":
    main()
