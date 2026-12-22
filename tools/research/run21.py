"""Preregistered option B. No target read in checkpoint selection."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from data21 import BASE, UNITS, config, data, split
from event_audit import evaluate_model
from floors21 import reduce_map
from pulsecheck_ml.training.loop import prepare_device, seed_everything
from screen import REG, SpatialAE, digest
from sklearn.metrics import roc_auc_score

KEYS = (
    "V2 Cut64 Raw128 Hz50 FFT2048 Drop V2.1 V2.2 V3.0 V3.1 V3.2 C5 C6 V3.3 D1 "
    "DN1 DN2 DN3-11 DN3-32 DN4-4 DN4-16 DN4-32 DN5-8 DN5-16 DN5-32 DN6-layer DN6-none "
    "Slim P3 P4 P5 P6 V3.4 V3.5 D6 D7 B4"
).split()
SEEDS = (42, 1337, 2026)


def model(key):
    if key in ("Slim", "P3", "P4", "P5", "P6"):
        from size21 import matched

        return matched(key)
    if key.startswith("DN"):
        from dense21 import dense

        return dense(key)
    return SpatialAE(**REG[key if key in REG else "V2"][2]), 32, 16


def write(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


class Context:
    def __init__(self, x, width, hop, drop=False):
        self.width = width
        self.hop = hop
        self.length = x.shape[-1]
        self.drop = drop
        starts = list(range(0, self.length - width + 1, hop))
        if starts[-1] + width < self.length:
            starts.append(self.length - width)
        self.starts = starts
        self.n = len(starts)
        self.indices = torch.tensor(starts, device=x.device)
        self.count = torch.tensor(
            np.bincount((np.array(starts)[:, None] + np.arange(width)).ravel()), device=x.device
        )
        assert len(self.count) == self.length and self.count.min() > 0

    def windows(self, x):
        return x.unfold(-1, self.width, 1).transpose(1, 2)

    def batches(self, x):
        size = 512 if self.hop == 1 else 64
        order = torch.randperm(len(x) * self.n).to(x.device)
        if self.hop == 1:
            view = self.windows(x)
            for ids in order.split(size):
                yield view[ids // self.n, ids % self.n][:, None]
        else:
            all_x = self.windows(x).index_select(1, self.indices).flatten(0, 1)[:, None]
            yield from all_x.index_select(0, order).split(size)

    def merge(self, err):
        out = err.new_zeros((len(err), err.shape[2], self.length))
        if self.hop == 1:
            for k in range(self.width):
                out[:, :, k : k + self.n] += err[:, :, :, k].transpose(1, 2)
        else:
            for i, k in enumerate(self.starts):
                out[:, :, k : k + self.width] += err[:, i]
        return out / self.count

    @torch.inference_mode()
    def maps(self, net, x):
        net.eval()
        parts = []
        for clips in x.split(8):
            z = self.windows(clips).index_select(1, self.indices).flatten(0, 1)[:, None]
            err = (net(z) - z).square().reshape(len(clips), self.n, x.shape[1], self.width)
            heat = self.merge(err)
            if self.drop:
                heat = heat[:, :-2]
            parts.append(heat)
        return torch.cat(parts)


def train(net, ctx, x, pair, dest, mu, sd):
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    history = {}
    best = -1
    for e in range(1, 11):
        net.train()
        for b in ctx.batches(x):
            opt.zero_grad()
            err = (net(b) - b).square()
            loss = err[:, :, :-2].mean() if ctx.drop else err.mean()
            loss.backward()
            opt.step()
        if e in (1, 3, 5, 10):
            score = ctx.maps(net, pair).mean((1, 2)).cpu().numpy()
            auc = roc_auc_score(np.repeat([0, 1], 24), score)
            history[e] = auc
            if auc > best:
                best = auc
                torch.save(
                    dict(
                        weights=net.state_dict(), mu=torch.tensor(mu), sd=torch.tensor(sd), epoch=e
                    ),
                    dest / "best.pt",
                )
    state = torch.load(dest / "best.pt", weights_only=True)
    net.load_state_dict(state["weights"])
    return history, state["epoch"]


def run(key, m, u, s, device):
    dest = BASE / "runs" / f"{key}_{m}_{u}_{s}"
    if (dest / "result.json").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    seed_everything(s)
    t = time.perf_counter()
    cfg = config(key)
    tr, pr, cal, tests = split(m, u)
    raw, pair, val, test, bench = data(m, u, cfg)
    mu = raw.mean((0, 2), dtype=np.float64).astype("f")[:, None]
    sd = raw.std((0, 2), dtype=np.float64).clip(0.001).astype("f")[:, None]
    drop = key == "Drop"

    def norm(a):
        z = (a - mu) / sd
        if drop:
            z = np.pad(np.delete(z, [2, 3], axis=1), ((0, 0), (0, 2), (0, 0)))
        return torch.from_numpy(z).to(device)

    x = norm(raw)
    net, width, hop = model(key)
    net.to(device)
    ctx = Context(x, width, hop, drop)
    spec = dict(
        key=key,
        machine=m,
        unit=u,
        seed=s,
        features=cfg.model_dump(),
        train=tr,
        proxy=pr,
        calibration=cal,
        runner=digest(Path(__file__).read_bytes()),
        torch=str(torch.__version__),
        context=width,
        hop=hop,
    )
    (dest / "run.json").write_text(json.dumps(spec))
    start = time.perf_counter()
    hist, epoch = train(net, ctx, x, norm(pair), dest, mu, sd)
    seconds = time.perf_counter() - start
    peaks = ctx.maps(net, norm(val)).amax((1, 2)).cpu().numpy()
    threshold = float(np.quantile(peaks, 0.99))
    scores = reduce_map(ctx.maps(net, norm(test)).cpu().numpy())
    write(
        dest / "scores.csv",
        [
            dict(path=p, label=y, mean=a, top5=b, p95=c)
            for (p, y), (a, b, c) in zip(tests.items(), scores, strict=True)
        ],
    )
    maps = ctx.maps(net, norm(bench)).cpu().numpy()
    if drop:
        maps = np.insert(maps, [2, 2], 0, axis=1)
    it = iter(zip(bench, maps, strict=True))

    def get_heat(mel):
        expected, heat = next(it)
        if not np.allclose(mel, expected, atol=1e-5):
            raise ValueError("Fixture mismatch")
        return heat

    rows = list(evaluate_model(m, u, cfg, get_heat, {"99": threshold}))
    assert len(rows) == len(bench) == 232
    write(dest / "events.csv", rows)
    record = dict(
        key=key,
        machine=m,
        unit=u,
        seed=s,
        history=hist,
        epoch=epoch,
        threshold=threshold,
        seconds=seconds,
        elapsed=time.perf_counter() - t,
        auc=roc_auc_score(list(tests.values()), scores[:, 0]),
    )
    tmp = dest / "result.tmp"
    tmp.write_text(json.dumps(record))
    tmp.replace(dest / "result.json")
    print(record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--keys", nargs="+", choices=KEYS, default=KEYS)
    args = p.parse_args()
    seed_everything(42)
    dev = prepare_device(args.device, 0.50)
    for key in args.keys:
        for u in UNITS:
            for m in ("fan", "pump"):
                for s in SEEDS:
                    if (BASE / "PAUSE").exists():
                        raise SystemExit
                    run(key, m, u, s, dev)
