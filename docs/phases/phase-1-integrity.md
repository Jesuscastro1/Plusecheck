# Phase 1 recording audit, 2026-12-19

Under ml/data/raw the union of the historical and current MIMII manifests and
DCASE confirmation manifest covers 6,759 WAVs. All source hashes matched, all
6,759 full-file hashes and all 6,759 decoded channel-zero hashes were unique.
No extra WAVs were found. This excludes exact duplicates at these two levels.
It cannot detect shifted overlaps, gain variants or shared recording sessions.

The original 2,400 recordings kept their split in the expanded 4,640-row
manifest. Training and validation contain normals only. For each type,
id_00/02 originally contributed 180 training and 60 validation clips each,
now 324 and 108 per ID including id_04. Each id_06 contributes only 300
normal and 100 abnormal test clips. Use splits-phase1.csv for the original
V2 cohort. In ml/src/pulsecheck_ml/training/train.py, fit_standardization
receives only training rows and the two PatchDataset instances receive
disjoint recording lists with shared training statistics. A patch remains
within its parent recording. This static check does not independently
recompute checkpoint statistics.

DCASE 2020 id_01/03/05 for both types (2,119 recordings) remain reserved
per the action log. Only file and decoded sample integrity were checked.
No features, predictions or performance metrics were computed on them.

## Reproduction

A broad directory scan hit inaccessible cache directories. Scope the audit
to raw data. Python wave rejected WAVEX format 65534, so use soundfile.
Run this Python from the repository root with .venv/Scripts/python.exe.

~~~python
from pathlib import Path
import csv, hashlib, collections

base = Path("ml/data")
seen = {}
for name, folder in [
    ("splits-phase1", "mimii"),
    ("splits", "mimii"),
    ("dcase2020-confirm", "dcase2020_eval"),
]:
    rows = list(csv.DictReader((base / "manifests" / (name + ".csv")).open()))
    print(
        name,
        len(rows),
        len(set(r["path"] for r in rows)),
        collections.Counter(
            (r["machine_type"], r["machine_id"], r.get("split"), r["label"]) for r in rows
        ),
    )
    for r in rows:
        p = base / "raw" / folder / r["path"]
        if p not in seen:
            data = p.read_bytes()
            import soundfile as sf

            pcm = sf.read(p, dtype="float32", always_2d=True)[0][:, 0].tobytes()
            seen[p] = (hashlib.sha256(data).hexdigest(), hashlib.sha256(pcm).hexdigest())
        assert seen[p][0] == r["source_sha256"]
print(
    len(seen),
    *[len(set(v)) for v in zip(*seen.values())],
    len(set((base / "raw").rglob("*.wav")) - seen.keys()),
)


def splits(name):
    return {
        r["path"]: r["split"] for r in csv.DictReader((base / "manifests" / (name + ".csv")).open())
    }


assert splits("splits-phase1").items() <= splits("splits").items()
~~~
