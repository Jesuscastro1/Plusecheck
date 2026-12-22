"""Probe latent coordinates on held-out source validation clips only."""

import csv
import json
import os
from functools import lru_cache
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.pipeline import features_from_wav
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.models.spatial import SpatialAE


@lru_cache(128)
def features(path, cfg):
    return features_from_wav(Path("ml/data/raw/mimii") / path, cfg)


def width(mass):
    if not mass.sum():
        return None
    lo, hi = np.searchsorted(mass.cumsum() / mass.sum(), [0.05, 0.95])
    return int(hi - lo + 1)


def probe(folder):
    run = json.loads((folder / "run.json").read_text())
    cfg = FeatureConfig(**run["features"])
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model = SpatialAE(**run["arch"]).eval()
    model.load_state_dict(state["weights"])
    assert not set(run["train"]).intersection(run["val"])
    chunks = []
    for path in run["val"]:
        assert path.split("/")[2] in {"id_00", "id_02", "id_04"} - {run["target"]}
        x = (features(path, cfg) - state["mu"].numpy()) / state["sd"].numpy()
        chunks.append(patches(x)[0][:-1])
    full = torch.from_numpy(np.concatenate(chunks))[:, None]
    activations = []
    energy = torch.zeros(cfg.n_mels, 32)
    for batch in full.split(32):
        batch.requires_grad_()
        z = model.encode(batch)
        activations.append(z.detach().transpose(0, 1).flatten(1))
        center = z[:, :, z.size(2) // 2, 2]
        grad = torch.autograd.grad(center.square().sum(), batch)[0]
        energy += grad.square().sum((0, 1))
    a = torch.cat(activations, dim=1)
    active = a[a.std(1) > 0]
    r = torch.corrcoef(active).abs()
    corr = (
        float(r.triu(1).sum() * 2 / (len(active) * (len(active) - 1))) if len(active) > 1 else None
    )
    return dict(
        variant=run["variant"],
        machine=run["machine"],
        target=run["target"],
        seed=run["seed"],
        patches=len(full),
        dead=int((a.amax(1) == 0).sum()),
        abs_corr=corr,
        mel90=width(energy.sum(1).numpy()),
        frames90=width(energy.sum(0).numpy()),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = [
        probe(d)
        for d in sorted(Path("ml/artifacts/screen").iterdir())
        if d.name.startswith(("V2_", "V3.1_")) and (d / "result.json").exists()
    ]
    with Path("experiments/phase-2/receptive.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for model in ("V2", "V3.1"):
        group = [r for r in rows if r["variant"] == model]
        for k in ("dead", "abs_corr", "mel90", "frames90"):
            values = [r[k] for r in group if r[k] is not None]
            print(model, k, len(values), min(values), np.mean(values), max(values))
