"""Agent 11: fault-recovery ensembles fixed before scoring.

Each component is standardized per outer unit i using only the healthy queries of the
other five units (source data), then combined by max or mean. The result is a 4D array
(outer unit, unit, draw, query) so evaluate.threshold also calibrates on folds that never
saw unit i. Target labels and target scores never enter normalization or the combination.
"""

import json
import time
from pathlib import Path

import numpy as np

from .common import ROOT, dataset

C = ("calibration:C_M0_max", "calibration:C_M12_max", "baseline:diagonal_mahalanobis")
# D fixed before any dsp score was evaluated: C plus Agent 07 hires and mod (mean, max-norm).
D = C + ("dsp:F_hires_mean_max", "dsp:F_mod_mean_max")
SETS = {
    5: {
        "A": ("v41:M12", "v41:M3", "v41:M10"),
        "B": ("v41:M12", "v41:M3", "v41:M10", "baseline:diagonal_mahalanobis"),
        "C": C,
        "D": D,
    },
    30: {"C": C, "D": D},
    100: {"C": C, "D": D},
}


def load(name, n):
    src, key = name.split(":")
    path = Path(".cache/v41/scores.npz") if src == "v41" else ROOT / f"{src}{n}.npz"
    with np.load(path) as z:
        return z[key].astype(np.float64)


def standardize(y, s):
    """(6 outer, 6, draws, 208): z-scores from other units' healthy queries only."""
    out = np.empty((6,) + s.shape)
    for i in range(6):
        h = np.concatenate([s[j][:, y[j] == 0].ravel() for j in range(6) if j != i])
        out[i] = (s - h.mean()) / max(h.std(), 1e-9)
    return out


def combine(y, comps):
    z = np.stack([standardize(y, c) for c in comps])
    return dict(max=z.max(axis=0), mean=z.mean(axis=0))


def main():
    _, y = dataset()
    with np.load(".cache/v41/scores.npz") as v:
        np.testing.assert_array_equal(v["y"], y)
    times = {}
    for n, sets in SETS.items():
        t = time.perf_counter()
        out = {}
        for tag, names in sets.items():
            for kind, a in combine(y, [load(m, n) for m in names]).items():
                out[f"E_{tag}_{kind}"] = a
        np.savez(ROOT / f"ensemble{n}.npz", **out)
        times[n] = time.perf_counter() - t
    meta = dict(
        agent=11,
        track="healthy-only",
        sets={str(n): {k: list(v) for k, v in s.items()} for n, s in SETS.items()},
        normalization="per outer unit z-score from other five units' healthy queries",
        note="2.5 s prefix probe not cached; excluded. M3/M10 exist for 5 draws only.",
        runtime_s=times,
        reproduction="uv run python -m experiments.v42.ensemble",
    )
    Path(__file__).with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(times)


if __name__ == "__main__":
    main()
