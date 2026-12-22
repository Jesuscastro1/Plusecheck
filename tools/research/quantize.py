"""Explore symmetric per-output INT8 weight rounding in float arithmetic."""

import csv
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.pipeline import features_from_wav
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.models.spatial import SpatialAE
from sklearn.metrics import roc_auc_score


@torch.inference_mode()
def simulate(variant, family):
    folder = Path("ml/artifacts/screen") / f"{variant}_{family}_id_04_42"
    run = json.loads((folder / "run.json").read_text())
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    cfg = FeatureConfig(**run["features"])
    model = SpatialAE(**run["arch"]).eval()
    model.load_state_dict(state["weights"])
    for layer in model.modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            dims = (0, 2, 3) if isinstance(layer, torch.nn.ConvTranspose2d) else (1, 2, 3)
            weight = layer.weight
            scale = (weight.abs().amax(dims, keepdim=True) / 127).clamp_min(1e-30)
            weight.copy_((weight / scale).round().clamp(-127, 127) * scale)
    with (folder / "scores.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len({r["path"] for r in rows}) == len(rows) == 208
    labels = [int(r["label"]) for r in rows]
    base = roc_auc_score(labels, [float(r["mean"]) for r in rows])
    scores = []
    for row in rows:
        mel = features_from_wav(Path("ml/data/raw/mimii") / row["path"], cfg)
        x = patches((mel - state["mu"].numpy()) / state["sd"].numpy())[0]
        batch = torch.from_numpy(x)[:, None]
        scores.append(float((model(batch) - batch).square().mean()))
    rounded = roc_auc_score(labels, scores)
    print(variant, family, base, rounded, base - rounded, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in ("V2", "V3.1"):
        for machine in ("fan", "pump"):
            simulate(name, machine)
