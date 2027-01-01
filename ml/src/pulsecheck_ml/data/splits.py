"""File-disjoint seen-unit evaluation plus strictly held-out machine identities."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

from pulsecheck_ml.data.manifest import Recording, check_output, read_manifest, write_manifest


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


def extend_splits(rows: list[Recording], base: list[Recording], seed: int = 42) -> list[Recording]:
    """Assign only recordings absent from `base`; every base assignment is preserved.

    Keeps earlier test sets intact (so results stay comparable) and guarantees that a
    checkpoint trained on base `train` rows never sees a test row of the extension.
    New normals of development units fill validation/test up to 20%/20% of that unit's
    total normals; the rest train. Held-out identities stay held out.
    """
    assert_no_leakage(base)
    current = {row.path: row for row in rows}
    for old in base:
        row = current.get(old.path)
        if row is None or row.source_sha256 != old.source_sha256:
            raise ValueError(f"Base recording missing or changed: {old.path}")
    assigned = {row.path for row in base}
    held_out = {row.identity for row in base if row.split == "test_unseen"}
    result = list(base)
    fresh = [row for row in rows if row.path not in assigned]
    for identity in sorted({row.identity for row in fresh}):
        unit_new = [row for row in fresh if row.identity == identity]
        if identity in held_out:
            result.extend(replace(row, split="test_unseen") for row in unit_new)
            continue
        unit_old = [row for row in base if row.identity == identity]
        normals = sorted(
            (row for row in unit_new if row.label == "normal"),
            key=lambda row: hashlib.sha256(f"{seed}:{row.source_sha256}".encode()).digest(),
        )
        total = len(normals) + sum(row.label == "normal" for row in unit_old)
        target = max(1, int(total * 0.2))
        need_val = max(0, target - sum(row.split == "validation" for row in unit_old))
        need_test = max(
            0, target - sum(r.split == "test_seen" and r.label == "normal" for r in unit_old)
        )
        for index, row in enumerate(normals):
            split = (
                "validation"
                if index < need_val
                else "test_seen"
                if index < need_val + need_test
                else "train"
            )
            result.append(replace(row, split=split))
        result.extend(
            replace(row, split="test_seen") for row in unit_new if row.label == "abnormal"
        )
    assert_no_leakage(result)
    if {row.identity for row in result if row.split == "test_unseen"} != held_out:
        raise ValueError("Extension changed the held-out identities")
    return sorted(result, key=lambda row: row.path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--base", type=Path, help="Existing split file whose assignments must be preserved"
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing output file")
    args = parser.parse_args()
    try:
        check_output(args.output, args.force)
    except FileExistsError as error:
        parser.error(str(error))
    rows = read_manifest(args.manifest)
    if args.base:
        result = extend_splits(rows, read_manifest(args.base), args.seed)
    else:
        result = split_recordings(rows, args.seed)
    write_manifest(result, args.output)


if __name__ == "__main__":
    main()
