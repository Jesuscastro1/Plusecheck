"""Parse MIMII folders into a portable, content-addressed recording manifest."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import soundfile as sf
from pulsecheck_ml.data.download import checksum


@dataclass(frozen=True)
class Recording:
    path: str
    dataset: str
    machine_type: str
    machine_id: str
    label: str
    domain: str
    snr_db: int
    duration_s: float
    sr: int
    source_sha256: str
    split: str = "unassigned"

    @property
    def identity(self) -> tuple[str, str, str]:
        return self.dataset, self.machine_type, self.machine_id


def build_manifest(root: Path, snr_db: int = 6) -> list[Recording]:
    rows = []
    for path in sorted(root.rglob("*.wav")):
        relative = path.relative_to(root)
        parts = relative.parts
        machine = next((part for part in parts if part in {"fan", "pump"}), None)
        machine_id = next((part for part in parts if re.fullmatch(r"id_\d+", part)), None)
        label = next((part for part in parts if part in {"normal", "abnormal"}), None)
        if not all((machine, machine_id, label)):
            raise ValueError(f"Unrecognized MIMII layout: {relative}")
        info = sf.info(str(path))
        if info.samplerate != 16000 or info.frames <= 0:
            raise ValueError(f"Unexpected MIMII audio geometry: {relative}")
        rows.append(
            Recording(
                relative.as_posix(),
                "MIMII",
                str(machine),
                str(machine_id),
                str(label),
                "original",
                snr_db,
                info.frames / info.samplerate,
                info.samplerate,
                checksum(path),
            )
        )
    if not rows:
        raise ValueError("No WAV files found; real dataset download may still be pending")
    return rows


def write_manifest(rows: list[Recording], path: Path) -> None:
    if not rows:
        raise ValueError("Cannot write an empty manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def check_output(path: Path, force: bool) -> None:
    """Refuse to replace a manifest: finished runs are pinned to its exact bytes."""
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists. Choose another --output or pass --force.")


def read_manifest(path: Path) -> list[Recording]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            Recording(
                path=row["path"],
                dataset=row["dataset"],
                machine_type=row["machine_type"],
                machine_id=row["machine_id"],
                label=row["label"],
                domain=row["domain"],
                snr_db=int(row["snr_db"]),
                duration_s=float(row["duration_s"]),
                sr=int(row["sr"]),
                source_sha256=row["source_sha256"],
                split=row["split"],
            )
            for row in csv.DictReader(handle)
        ]


def resolve_recording(root: Path, row: Recording) -> Path:
    target = (root / row.path).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError("Manifest path escapes audio root")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snr", type=int, choices=[-6, 0, 6], default=6)
    parser.add_argument("--force", action="store_true", help="Replace an existing output file")
    args = parser.parse_args()
    try:
        check_output(args.output, args.force)
    except FileExistsError as error:
        parser.error(str(error))
    write_manifest(build_manifest(args.root, args.snr), args.output)


if __name__ == "__main__":
    main()
