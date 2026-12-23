"""Development-only paired feature extraction. Never open confirmation inputs."""

import csv
import hashlib
import time
from pathlib import Path

import numpy as np
from scipy.signal import hilbert, welch

from experiments.v4.development import FOLDS, load

ROOT = Path(".cache/v41")
UNITS = tuple(f"{m}/id_{i:02d}" for m in ("fan", "pump") for i in (0, 2, 4))
DURATIONS = (10, 5, 2.5)


def vector(x):
    _, w = welch(x, 16000, nperseg=1024)
    analytic = abs(hilbert(x))
    _, e = welch(analytic, 16000, nperseg=4096)

    def db(a):
        return 10 * np.log10(np.maximum(a, 1e-24))

    win = x[: len(x) // 400 * 400].reshape(-1, 400)
    rms = np.sqrt(np.mean(win**2, axis=1))
    bands = abs(np.fft.rfft(win * np.hanning(400)))[:, 1:].reshape(len(win), 20, 10)
    power = np.sum(bands**2, axis=2)
    norm = power / np.maximum(power.mean(axis=0), 1e-15)
    sk = np.mean(norm**2, axis=0) - 2
    temporal = np.array(
        [
            np.std(rms) / np.mean(rms),
            np.max(rms) / np.mean(rms),
            np.max(abs(x)) / np.std(x),
            np.mean(abs(np.diff(rms))) / np.mean(rms),
        ]
    )
    return dict(
        envelope=db(e[1:257]),
        welch=db(w[1:]),
        sk=sk,
        transient=temporal,
        level=db(np.mean(x.astype(float) ** 2)),
        state=np.median(db(power), axis=0),
        clipping=np.mean(abs(x) >= 0.999),
    )


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    with FOLDS.open() as f:
        rows = list(csv.DictReader(f))
    for unit in UNITS:
        start = time.monotonic()
        subset = [r for r in rows if r["machine_type"] + "/" + r["target"] == unit]
        tests = [r for r in subset if r["role"] == "target_test"]
        banks = [
            sorted(
                (int(r["rank"]), r["path"])
                for r in subset
                if r["role"] == "enroll"
                and int(r["draw"]) == d
                and r["label"] == "normal"
                and int(r["rank"]) < 15
            )
            for d in range(5)
        ]
        sources = sorted({q for bank in banks for _, q in bank})
        paths = [r["path"] for r in tests] + sources
        if (
            len(tests) != 208
            or len(paths) != len(set(paths))
            or any(
                [n for n, _ in b] != list(range(15)) or len(set(q for _, q in b)) != 15
                for b in banks
            )
        ):
            raise ValueError("Invalid or overlapping development fold")
        feats = {}
        hashes = set()
        for path in paths:
            x = load(path)
            digest = hashlib.sha256(x.tobytes()).digest()
            if digest in hashes or len(x) != 160000:
                raise ValueError("Duplicate or invalid source")
            hashes.add(digest)
            for duration in DURATIONS:
                for k, v in vector(x[: int(duration * 16000)]).items():
                    feats.setdefault(f"{duration}_{k}", []).append(v)
        np.savez(
            ROOT / (unit.replace("/", "_") + ".npz"),
            paths=paths,
            banks=[[paths.index(q) for _, q in b] for b in banks],
            labels=[int(r["label"] == "abnormal") for r in tests],
            **feats,
        )
        print(unit, len(paths), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    build()
