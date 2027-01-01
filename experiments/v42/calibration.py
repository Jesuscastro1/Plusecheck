"""Agent 02: per-unit calibration from the five healthy references only.

Each reference is scored leave-one-out against the other four with the same
scorer, giving five healthy self-scores r. Query scores are normalized per
draw (monotonic within a draw, so per-draw AUC is unchanged); the 5% cutoff is
then transferred from the other units' normalized healthy scores exactly as in
evaluate.threshold. Query labels and query scores never enter r.
"""

import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .common import ROOT, banks, dataset

SCORERS = ("M0", "M1", "M12")
FLOOR = 1e-3


def score(e, w, rows, ref):
    """M0/M1/M12 for rows e,w against reference indices ref (as in baseline.build)."""
    r = e[ref]
    med = np.median(r, axis=0)
    delta = abs(e[rows] - med)
    raw = delta.mean(axis=1)
    spread = np.median(abs(r - med), axis=0)
    nn = cdist(w[rows], w[ref], "cityblock").min(axis=1) / w.shape[1]
    offset = np.median(abs(r - med).mean(axis=1))
    return dict(
        M0=raw,
        M1=(delta / np.maximum(1.0, 1.4826 * spread)).mean(axis=1),
        M12=0.5 * (raw + nn - offset),
    )


def self_scores(e, w, idx):
    """Leave-one-out healthy scores of the five references (dict of length-5 arrays)."""
    out = {k: [] for k in SCORERS}
    for k in range(len(idx)):
        rest = np.delete(idx, k)
        s = score(e, w, idx[k : k + 1], rest)
        for name in SCORERS:
            out[name].append(s[name][0])
    return {k: np.array(v) for k, v in out.items()}


def normalize(q, r):
    med = np.median(r)
    scale = max(np.median(abs(r - med)) * 1.4826, FLOOR * max(abs(med), 1.0))
    return dict(
        z=(q - med) / scale,
        ratio=q / max(abs(med), FLOOR),
        max=q - r.max(),
        maxratio=q / max(abs(r.max()), FLOOR),
    )


def build(data, n):
    out = {}
    for b in data:
        e = b["10_envelope"].astype(float)
        w = b["10_welch"].astype(float)
        for idx in banks(b, n):
            q = score(e, w, slice(0, 208), idx)
            r = self_scores(e, w, idx)
            for name in SCORERS:
                out.setdefault(f"C_{name}_raw", []).append(q[name])
                for kind, v in normalize(q[name], r[name]).items():
                    out.setdefault(f"C_{name}_{kind}", []).append(v)
    return {k: np.array(v).reshape(6, n, 208) for k, v in out.items()}


def main():
    data, _ = dataset()
    times = {}
    for n in (5, 30, 100):
        t = time.perf_counter()
        s = build(data, n)
        with np.load(ROOT / f"baseline{n}.npz") as z:
            for k in SCORERS:
                np.testing.assert_allclose(s[f"C_{k}_raw"], z[k], rtol=1e-6, atol=1e-6)
        np.savez(ROOT / f"calibration{n}.npz", **s)
        times[n] = time.perf_counter() - t
    meta = dict(
        agent=2,
        track="healthy-only",
        method="leave-one-out self-scores of the 5 references; per-draw normalization; "
        "other-unit 5% cutoff transfer",
        auc_note="per-draw monotonic transform: AUC identical to raw scorer by construction",
        runtime_s=times,
        reproduction="uv run python -m experiments.v42.calibration",
    )
    Path(__file__).with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(times)


if __name__ == "__main__":
    main()
