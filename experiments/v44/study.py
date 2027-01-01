"""Run after features. Output contains only development diagnostics."""

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from experiments.v41.cache import UNITS
from experiments.v41.study import cutoff
from experiments.v42.evaluate import decisions, ranking

from .features import ROOT
from .mil import Bag, windows

OUT = Path("experiments/v44")


def split(i):
    cal = (i + 1) % 3 + 3 * (i // 3)
    val = (i + 3) % 6
    return sorted(set(range(6)) - {i, cal, val}), val, cal


def fit(x, y, i, mode, seed, weighted=False, norm=None, width=64, probe=None):
    torch.manual_seed(seed)
    train, v, c = split(i)
    a = x[train].flatten(0, 1)
    b = y[train].flatten()
    mu = a.mean((0, 1))
    sd = a.std((0, 1)).clamp_min(0.001)
    z = (x - mu) / sd
    net = Bag(mode, norm, width)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=(1 - b).sum() / b.sum() if weighted else None)
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    best = float("inf")
    curve = []
    start = time.perf_counter()
    training = z[train].flatten(0, 1)
    for epoch in range(8 if norm else 20):
        net.train()
        total = 0.0
        for idx in torch.randperm(len(b)).split(64):
            opt.zero_grad()
            batch_loss = loss(net(training[idx])["logit"], b[idx])
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            total += batch_loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            valid = loss(net(z[v])["logit"], y[v]).item()
        if not np.isfinite(valid):
            raise ValueError("nonfinite validation loss")
        curve.append([total / len(b), valid])
        if valid < best:
            state = copy.deepcopy(net.state_dict())
            best = valid
            step = epoch
        elif epoch - step >= 3:
            break
    net.load_state_dict(state)
    elapsed = time.perf_counter() - start
    with torch.no_grad():
        cal = net(z[c])["logit"].numpy()
        start = time.perf_counter()
        out = net(z[i])
        ms = (time.perf_counter() - start) * 1000 / len(y[i])
        score = out["logit"].numpy()
        w = out["weights"]
        omit = torch.ones_like(w, dtype=torch.bool).scatter_(1, w.argmax(1, keepdim=True), False)
        removed = net(z[i], omit)["logit"]
        replaced = net(torch.where(omit[..., None], z[i], z[c, y[c] == 0][0]))["logit"]
        if probe is not None:
            probe(net, mu, sd)
    cy = y[c].numpy()
    t = cutoff(cal[cy == 0], 0.05)
    platt = LogisticRegression().fit(cal[:, None], cy)
    prob = platt.predict_proba(score[:, None])[:, 1]
    truth = y[i].numpy().astype(int)
    metrics = ranking(truth, score[None]) | decisions(truth, score[None], t)
    return (
        metrics
        | dict(
            seconds=elapsed,
            ms_per_clip=ms,
            curve=curve,
            best_epoch=step,
            parameters=sum(p.numel() for p in net.parameters()),
            platt_slope=float(platt.coef_[0, 0]),
            removed_mean_delta=float((removed - out["logit"]).mean()),
            replacement_mean_delta=float((replaced - out["logit"]).mean()),
        ),
        np.stack((score, out["probability"].numpy(), prob)),
        w.numpy(),
    )


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = np.load(ROOT / "verified.npz")
    y = torch.tensor(data["y"], dtype=torch.float)
    raw = torch.from_numpy(data["x"])
    results = {}
    for size in [20, 10, 40, 80, 0]:
        if size:
            x, times = windows(raw, size)
        configs = (
            [(m, 44, False) for m in ["mean", "max", "topk", "lse", "attention"]]
            if size == 20
            else [("attention", 44, False)]
        )
        if size == 20:
            configs.extend([("attention", 45, False), ("attention", 44, True)])
        if not size:
            configs = [("attention", 44, False)] * 3
        for j, (mode, seed, weight) in enumerate(configs):
            norm, width = None, 64
            name = f"{mode}-{size}-{seed}" + ("-weighted" if weight else "")
            if not size:
                bins, norm, width = [(64, "group", 64), (64, "batch", 64), (128, "group", 128)][j]
                x, times = windows(torch.from_numpy(np.load(ROOT / f"mel{bins}.npy")), 20)
                name = f"cnn-{bins}-{norm}-{width}"
            fits = [fit(x, y, i, mode, seed, weight, norm, width) for i in range(6)]
            units = {u: f[0] for u, f in zip(UNITS, fits, strict=True)}
            np.savez(
                ROOT / f"{name}.npz",
                scores=np.stack([f[1] for f in fits]),
                weights=np.stack([f[2] for f in fits]),
                times=times,
            )
            results[name] = units
            (OUT / "fits.json").write_text(json.dumps(results, allow_nan=False))
            print(
                name,
                [
                    round(np.mean([r[k] for r in units.values()]), 4)
                    for k in ("auc", "fpr", "recall")
                ],
                flush=True,
            )


if __name__ == "__main__":
    main()
