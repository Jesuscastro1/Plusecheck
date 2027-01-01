"""Frozen six-unit development only. Verify lineage before returning features."""

import hashlib
import json
from pathlib import Path

import numpy as np
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.melspec import mel_filterbank

from experiments.v41.cache import UNITS, load
from experiments.v42.common import dataset

ROOT = Path(".cache/v44")


def extract():
    data, y = dataset()
    manifest = json.loads(Path("experiments/v43/manifest.json").read_text())["units"]
    seen = set()
    features = []
    banks = {n: mel_filterbank(FeatureConfig(n_mels=n)) for n in (64, 128)}
    mel = {n: [] for n in banks}
    for unit, b in zip(UNITS, data, strict=True):
        digest = hashlib.sha256()
        for i, path in enumerate(b["paths"]):
            if Path(path).is_absolute() or ".." in Path(path).parts:
                raise ValueError("unsafe source")
            x = load(path)
            h = hashlib.sha256(x.tobytes()).digest()
            if h in seen or x.shape != (160000,) or not np.isfinite(x).all():
                raise ValueError("invalid or repeated recording")
            seen.add(h)
            digest.update(path.encode() + h)
            if i < y.shape[1]:
                power = abs(np.fft.rfft(x.reshape(-1, 400) * np.hanning(400), 1024)) ** 2
                for n, bank in banks.items():
                    mel[n].append(np.log(power @ bank.T + 1e-10).astype("f"))
                spec = np.fft.rfft(x.reshape(-1, 400) * np.hanning(400))[:, 1:]
                features.append(
                    np.log(np.maximum((abs(spec) ** 2).reshape(400, 20, 10).sum(-1), 1e-12)).astype(
                        "f"
                    )
                )
        if digest.hexdigest() != manifest[unit]["hash"]:
            raise ValueError(unit)
        print(unit, len(seen), flush=True)
    ROOT.mkdir(exist_ok=True)
    for n, rows in mel.items():
        np.save(ROOT / f"mel{n}.npy", np.stack(rows).reshape(6, 208, 400, n))
    np.savez(ROOT / "verified.npz", x=np.stack(features).reshape(6, 208, 400, 20), y=y)


if __name__ == "__main__":
    extract()
