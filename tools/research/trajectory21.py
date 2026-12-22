"""Diagnostic trajectories. Target AUC is read only after training finishes."""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from floors21 import DEST
from full_source import fold, training_batches, validation_loss
from matrix import cached, jobs, location
from pulsecheck_ml.training.loop import prepare_device, seed_everything
from screen import REG, FeatureConfig, SpatialAE, patches
from sklearn.metrics import roc_auc_score

BASE = Path("ml/artifacts/corrections/trajectory")
POINTS = (5, 10, 20, 40, 100)


def run(job, device):
    _, m, u, s = job
    dest = BASE / "{}_{}_{}_{}".format(*job)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "curve.json").exists():
        return
    seed_everything(s)
    train, val, test = fold(m, u)
    cfg = FeatureConfig(n_mels=64)
    raw = np.stack([cached(p, cfg) for p in train])
    mu = raw.mean((0, 2), dtype=np.float64).astype("f")[:, None]
    sd = raw.std((0, 2), dtype=np.float64).clip(0.001).astype("f")[:, None]

    def batch(values):
        return torch.from_numpy(np.concatenate([patches((a - mu) / sd)[0] for a in values]))[
            :, None
        ].to(device)

    x = batch(raw)
    y = batch(cached(p, cfg) for p in val)
    net = SpatialAE(**REG["V2"][2]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    losses = []
    t = time.perf_counter()
    for e in range(1, 101):
        net.train()
        for b in training_batches(x, True):
            opt.zero_grad()
            (net(b) - b).square().mean().backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            losses.append(validation_loss(net, y))
        if e in POINTS:
            torch.save(
                dict(weights=net.state_dict(), mu=torch.tensor(mu), sd=torch.tensor(sd)),
                dest / f"{e}.pt",
            )
            print(job, e, losses[-1], round(time.perf_counter() - t, 1), flush=True)
    legacy = json.loads((location(job) / "history.json").read_text())
    diff = max(abs(a - b) for a, b in zip(losses, legacy, strict=False))
    (dest / "loss.json").write_text(json.dumps(losses))
    rows = []
    with torch.inference_mode():
        z = batch(cached(p, cfg) for p in test)
        for e in POINTS:
            net.load_state_dict(torch.load(dest / f"{e}.pt", weights_only=True)["weights"])
            scores = (
                torch.cat([(net(b) - b).square() for b in z.split(64)])
                .reshape(len(test), -1)
                .mean(1)
                .cpu()
                .numpy()
            )
            rows.append(
                dict(
                    machine=m,
                    unit=u,
                    seed=s,
                    epoch=e,
                    auc=roc_auc_score(list(test.values()), scores),
                    loss=losses[e - 1],
                    legacy_epochs=len(legacy),
                    max_loss_delta=diff,
                )
            )
    (dest / "curve.json").write_text(json.dumps(rows))


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sum([json.loads(p.read_text()) for p in sorted(BASE.glob("*/curve.json"))], [])
    with (DEST / "trajectories.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    fig, axes = plt.subplots(6, 3, figsize=(12, 15), layout="constrained")
    for ax, i in zip(axes.flat, range(0, len(rows), 5), strict=True):
        group = rows[i : i + 5]
        r = group[0]
        ax.plot(POINTS, [v["auc"] for v in group], "o-", color="#006e71")
        ax.set_ylim(0, 1)
        ax.axhline(0.5, ls=":", color="grey")
        ax.set_title(f"{r['machine']} {r['unit']} / {r['seed']}")
        ax.twinx().plot(POINTS, [v["loss"] for v in group], "s--", color="#bd5126")
    fig.suptitle("Epoch  |  AUC (teal, left) and validation MSE (orange, right)")
    fig.savefig(DEST / "trajectories.png")


if __name__ == "__main__":
    seed_everything(42)
    device = prepare_device("cuda", 0.5)
    for j in jobs():
        if j[0] == "V2":
            run(j, device)
    plot()
