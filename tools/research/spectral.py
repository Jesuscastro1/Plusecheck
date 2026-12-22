"""Phase 2.1 CPU diagnostics for archived development checkpoints. No training."""

import csv
import json
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import torch
from matrix import BASE, location
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.melspec import mel_centers, mel_filterbank
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.models.spatial import SpatialAE
from screen import digest, feature

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEST = Path("experiments/phase-2.1")
UNITS = list(product(("fan", "pump"), ("id_00", "id_02", "id_04")))
KEYS = ("V2", "V2.1", "V3.1")
SEEDS = (42, 1337, 2026)


def read(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    rows = list(rows)
    with (DEST / f"spectral-{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load(folder):
    run = json.loads((folder / "run.json").read_text())
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model = SpatialAE(**run["arch"])
    model.load_state_dict(state["weights"])
    return model.eval(), FeatureConfig(**run["features"]), state["mu"].numpy(), state["sd"].numpy()


def bank():
    rows = []
    for n, fmin, fft in [
        (64, 20, 1024),
        (128, 20, 1024),
        (128, 50, 1024),
        (128, 100, 1024),
        (128, 20, 2048),
    ]:
        cfg = FeatureConfig(n_mels=n, fmin=fmin, n_fft=fft)
        edges = mel_centers(cfg)
        for i, weights in enumerate(mel_filterbank(cfg)):
            rows.append(
                dict(
                    mels=n,
                    fmin=fmin,
                    fft=fft,
                    bin=i,
                    hz=edges[i + 1],
                    width_hz=edges[i + 2] - edges[i],
                    support=np.count_nonzero(weights),
                    weight_sum=weights.sum(),
                    slaney_area=True,
                )
            )
    save("bank", rows)
    logs = [
        p
        for p in Path("ml/artifacts").rglob("*")
        if p.suffix in (".log", ".out", ".err")
        and "dcase" not in str(p).lower()
        and "confirm" not in str(p).lower()
        and p.is_file()
    ]
    save(
        "logs",
        [
            dict(
                path=p.as_posix(),
                matches=p.read_text(errors="ignore").lower().count("empty filters detected"),
            )
            for p in sorted(logs)
        ],
    )
    rows = []
    for (m, t), k, s in product(UNITS, KEYS, SEEDS):
        folder = location((k, m, t, s))
        _, cfg, _, sd = load(folder)
        median = np.median(sd)
        for i, std in enumerate(sd[:, 0]):
            rows.append(
                dict(
                    run=folder.name,
                    bin=i,
                    sd=std,
                    ratio=std / median,
                    near_zero=std < 0.001 * median,
                    floor_changed=std < 0.1 * median,
                )
            )
    save("std", rows)
    print("minimum ratio", min(r["ratio"] for r in rows), flush=True)


def inputs(paths, cfg, mu, sd):
    result = []
    for p in paths:
        cache = BASE / "features" / cfg.fingerprint() / (digest(p.encode()) + ".npy")
        x = np.load(cache, allow_pickle=False) if cache.exists() else feature(p, cfg)
        result.append(patches((x - mu) / sd)[0])
    return torch.from_numpy(np.concatenate(result))[:, None]


def residuals():
    rows = []
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
    for key, ax in zip(KEYS[:2], axes, strict=True):
        groups = []
        for m, t in UNITS:
            folder = location((key, m, t, 42))
            model, cfg, mu, sd = load(folder)
            table = read(folder / "scores.csv")
            errors = []
            for start in range(0, len(table), 4):
                chunk = table[start : start + 4]
                x = inputs([r["path"] for r in chunk], cfg, mu, sd)
                e = (
                    (model(x) - x)
                    .square()
                    .reshape(len(chunk), -1, cfg.n_mels, 32)
                    .mean((1, 3))
                    .numpy()
                )
                np.testing.assert_allclose(e.mean(1), [float(r["mean"]) for r in chunk], rtol=1e-4)
                errors.extend(e)
            labels = np.array([int(r["label"]) for r in table])
            means = np.stack([np.mean(np.array(errors)[labels == i], axis=0) for i in (0, 1)])
            groups.append(means)
            for i, (a, b) in enumerate(means.T):
                rows.append(dict(run=folder.name, bin=i, normal=a, abnormal=b))
            print("residuals", folder.name, flush=True)
        for y, label in zip(np.mean(groups, axis=0), ("Normal", "Abnormal"), strict=True):
            ax.plot(y, label=label)
        ax.set(
            title=f"V2 · {cfg.n_mels} Mel bins · six units, seed 42",
            ylabel="Mean squared error",
            xlabel="Mel bin (zero-based)",
        )
        ax.legend()
    fig.savefig(DEST / "spectral-residuals.png", dpi=150)
    save("residuals", rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    with torch.inference_mode():
        bank()
        residuals()
