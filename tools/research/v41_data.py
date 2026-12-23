"""MIMII DUE v1.01 isolated noncommercial development ingestion."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import shutil
import struct
import subprocess
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.spatial import cKDTree

ROOT = Path("ml/data/raw/v41")
SOURCE = "https://zenodo.org/records/4740355"
FILES = {
    "fan": (1072486301, "2fd8c081d1adf559372763f204fd154f"),
    "pump": (1077021452, "8c7090f0974336404070315a1e1445f4"),
}
LICENSE = "CC-BY-NC-SA-4.0"


def archive(machine):
    return ROOT / f"dev_data_{machine}.zip"


def verify(machine, download=False):
    path = archive(machine)
    size, md5 = FILES[machine]
    if download and (not path.exists() or path.stat().st_size < size):
        if shutil.disk_usage(ROOT).free < size + 2**30:
            raise ValueError("Insufficient storage")
        subprocess.run(
            [
                "curl.exe",
                "-fLsS",
                "-C",
                "-",
                "-o",
                str(path),
                f"{SOURCE}/files/{path.name}?download=1",
            ],
            check=True,
        )
    if path.stat().st_size != size:
        raise ValueError("Incomplete ZIP")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != md5:
            raise ValueError("Publisher digest mismatch")
    return path


def parse(machine, name):
    match = re.fullmatch(
        rf"{machine}/(train|source_test|target_test)/section_(\d+)_(source|target)_"
        r"(train|test)_(normal|anomaly)_(\d+)(?:_[^/]+)?\.wav",
        name,
    )
    if not match:
        raise ValueError(name)
    directory, section, domain, split, condition, _ = match.groups()
    if directory != ("train" if split == "train" else domain + "_test") or (
        split == "train" and condition != "normal"
    ):
        raise ValueError("Unexpected split")
    return dict(
        dataset="MIMII DUE",
        dataset_version="1.01",
        source_url=SOURCE,
        file_path=name,
        machine_type=machine,
        section=section,
        physical_machine_id=None,
        recording_session=None,
        operating_state=None,
        raw_attributes="_".join(Path(name).stem.split("_")[6:]) or None,
        domain=domain,
        condition=condition,
        recording_device=None,
        license=LICENSE,
        split=split,
    )


def decode(raw):
    with sf.SoundFile(io.BytesIO(raw)) as f:
        if (f.samplerate, f.channels, len(f), f.subtype) != (16000, 1, 160000, "PCM_16"):
            raise ValueError("Unexpected audio format")
        return f.read(dtype="int16").astype("<i2")


def fingerprint(pcm):
    # Gain-insensitive 100 ms energy envelopes, candidate screen only.
    power = np.mean(pcm.astype(float).reshape(100, -1) ** 2, axis=1)
    trace = np.log(np.maximum(power, 1))
    trace -= trace.mean()
    return trace / max(float(np.linalg.norm(trace)), 1e-9)


def index(machine, path):
    rows = []
    features = []
    with zipfile.ZipFile(path) as z:
        for entry in z.infolist():
            if not entry.filename.lower().endswith(".wav"):
                continue
            row = parse(machine, entry.filename)
            raw = z.read(entry)
            pcm = decode(raw)
            row.update(
                audio_sha256=hashlib.sha256(raw).hexdigest(),
                decoded_audio_hash=hashlib.sha256(pcm.tobytes()).hexdigest(),
                archive=path.name,
                sample_rate=16000,
                channels=1,
                duration_seconds=10,
                silent=not bool(pcm.any()),
                rail_samples=int(np.count_nonzero((pcm == -32768) | (pcm == 32767))),
            )
            features.append(fingerprint(pcm))
            rows.append(row)
    if not rows or len(set(r["file_path"] for r in rows)) != len(rows):
        raise ValueError("Invalid archive members")
    (ROOT / f"{machine}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    return rows, features


def read_haasd_idx(path):
    """Only accept the published 250x1 big-endian float vectors or uint8 labels."""
    with gzip.open(path, "rb") as f:
        kind, count = struct.unpack(">II", f.read(8))
        if count not in (12000, 20000):
            raise ValueError("Unexpected IDX count")
        if kind == 0xD03 and struct.unpack(">II", f.read(8)) == (250, 1):
            return np.frombuffer(f.read(4 * 250 * count + 1), dtype=">f4").reshape(count, 250)
        if kind == 0x801:
            return np.frombuffer(f.read(count + 1), dtype="u1").reshape(count)
        raise ValueError("Unknown IDX representation")


def read_haasd_pressure(path):
    """Retain native pressure units. No conversion to normalized microphone audio."""
    from scipy.io import loadmat

    mat = loadmat(path, simplify_cells=True)
    file = mat["File_Header"]
    signal = np.asarray(mat["Channel_1_Data"], dtype=np.float64)
    sr = float(file["SampleFrequency"])
    if (
        mat["Channel_1_Header"]["Unit"] != "Pa"
        or signal.ndim != 1
        or len(signal) != int(file["NumberOfSamplesPerChannel"])
        or not np.isfinite(signal).all()
        or not sr.is_integer()
        or sr <= 0
    ):
        raise ValueError("Invalid pressure channel")
    return signal, int(sr)


def compare_mimii(rows, features):
    """Inspect only previously used development machine channels."""
    root = Path("ml/data/raw/mimii")
    with Path("ml/data/manifests/mimii.csv").open() as f:
        files = [r for r in csv.DictReader(f) if r["machine_id"] in ("id_00", "id_02", "id_04")]
    fingerprints = []
    hashes = set()
    for record in files:
        path = (root / record["path"]).resolve()
        if (
            not path.is_relative_to(root.resolve())
            or path.parent.parent.name != record["machine_id"]
        ):
            raise ValueError("Ineligible development path")
        pcm, rate = sf.read(path, dtype="int16", always_2d=True)
        if rate != 16000 or len(pcm) != 160000:
            raise ValueError("Unexpected MIMII format")
        channel = pcm[:, 0].astype("<i2")
        fingerprints.append(fingerprint(channel))
        hashes.add(hashlib.sha256(channel.tobytes()).hexdigest())
    neighbors = cKDTree(features).query_ball_tree(cKDTree(fingerprints), 0.1)
    pairs = [
        [rows[i]["file_path"], files[j]["path"]] for i, hits in enumerate(neighbors) for j in hits
    ]
    (ROOT / "mimii_candidates.json").write_text(json.dumps(pairs), encoding="utf8")
    return dict(
        checked=len(files),
        near_pairs=len(pairs),
        decoded_overlap=sum(r["decoded_audio_hash"] in hashes for r in rows),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--compare-mimii", action="store_true")
    parser.add_argument("--machines", nargs="+", choices=list(FILES), default=list(FILES))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = []
    features = []
    for machine in dict.fromkeys(args.machines):
        r, x = index(machine, verify(machine, args.download))
        rows.extend(r)
        features.extend(x)
    with Path("ml/data/manifests/mimii.csv").open() as f:
        known = {r["source_sha256"] for r in csv.DictReader(f)}
    pairs = sorted(cKDTree(features).query_pairs(0.1))
    (ROOT / "candidates.json").write_text(
        json.dumps([[rows[i]["file_path"], rows[j]["file_path"]] for i, j in pairs]),
        encoding="utf-8",
    )
    comparison = compare_mimii(rows, features) if args.compare_mimii else None
    out = dict(
        mimii_channel_zero=comparison,
        manifest_sha256={
            m: hashlib.sha256((ROOT / f"{m}.jsonl").read_bytes()).hexdigest() for m in args.machines
        },
        experiment_id="V41-E002",
        agent=1,
        git_commit="12878d1",
        hypothesis="Inspect domain counts and possible duplicates before evaluation",
        dataset=SOURCE,
        version="1.01",
        license=LICENSE,
        split="development official roles only",
        training=None,
        enrollment=None,
        seed=None,
        architecture=None,
        preprocessing="native PCM16",
        metrics="counts, hashes, envelope distances",
        memory_bytes=None,
        runtime_s=time.perf_counter() - start,
        free_bytes=shutil.disk_usage(ROOT).free,
        archives={m: FILES[m] for m in args.machines},
        recordings=len(rows),
        counts=Counter(
            "/".join(r[k] for k in ("machine_type", "section", "split", "domain", "condition"))
            for r in rows
        ),
        silent=sum(r["silent"] for r in rows),
        rail_clips=sum(bool(r["rail_samples"]) for r in rows),
        raw_duplicates=len(rows) - len(set(r["audio_sha256"] for r in rows)),
        decoded_duplicates=len(rows) - len(set(r["decoded_audio_hash"] for r in rows)),
        mimii_raw_overlap=sum(r["audio_sha256"] in known for r in rows),
        candidate_pairs=len(pairs),
        cross_split_pairs=sum(rows[i]["split"] != rows[j]["split"] for i, j in pairs),
        limitations="Cannot prove session or physical machine independence. DCASE sealed.",
        recommendation="Research use only. Review flagged pairs before experimentation.",
        reproduce="python tools/research/v41_data.py --machines "
        + " ".join(args.machines)
        + (" --compare-mimii" if args.compare_mimii else ""),
    )
    Path("experiments/v41/data.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print({k: v for k, v in out.items() if k not in ("counts", "archives")})


if __name__ == "__main__":
    main()
