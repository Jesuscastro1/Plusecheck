"""Read only the six frozen development units and verify cached DSP inputs."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from experiments.v41.cache import UNITS, load, vector
from experiments.v42.common import dataset

OUT = Path("experiments/v43")
CACHE = Path(".cache/v43")


def replay():
    data, _ = dataset()
    seen = set()
    result = {}
    start = time.perf_counter()
    CACHE.mkdir(exist_ok=True, parents=True)
    for unit, b in zip(UNITS, data, strict=True):
        digest = hashlib.sha256()
        for i, path in enumerate(b["paths"]):
            if Path(path).is_absolute() or ".." in Path(path).parts:
                raise ValueError(path)
            x = load(path)
            fingerprint = hashlib.sha256(x.tobytes()).digest()
            if fingerprint in seen or x.shape != (160000,) or not np.isfinite(x).all():
                raise ValueError(path)
            seen.add(fingerprint)
            digest.update(path.encode() + fingerprint)
            for k, v in vector(x).items():
                np.testing.assert_allclose(v, b["10_" + k][i], atol=1e-5, rtol=1e-5)
        result[unit] = dict(files=len(b["paths"]), hash=digest.hexdigest())
        print(unit, len(seen), flush=True)
        (CACHE / "verified.json").write_text(json.dumps(result))
    (OUT / "manifest.json").write_text(
        json.dumps(
            dict(
                units=result,
                seconds=time.perf_counter() - start,
                lineage="SHA256 ordered path + SHA256 decoded samples",
                queries=208,
                enrollment=5,
                draws=[5, 30, 100],
                seed=4100,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    replay()
