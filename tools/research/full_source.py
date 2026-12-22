"""Full source training on the inspected id_04 fold. Use from the repo root."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.models.spatial import SpatialAE
from pulsecheck_ml.training.loop import prepare_device, seed_everything
from screen import FOLDS, REG, digest, feature, roles
from sklearn.metrics import roc_auc_score

ROOT = Path("ml/artifacts/full-source")


def fold(machine, target="id_04"):
    _, _, tests = roles(machine, target)
    with FOLDS.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["machine_type"] == machine and r["target"] == target and r["label"] == "normal"
        ]
    train, val = (
        [r["path"] for r in rows if r["role"] == role]
        for role in ["reference_train", "reference_validation"]
    )
    if (len(train), len(val), len(set(train + val + list(tests)))) != (648, 216, 1072):
        raise ValueError("Invalid source split")
    source = {"id_00", "id_02", "id_04"} - {target}
    if len(source) != 2 or any(p.split("/")[2] not in source for p in train + val):
        raise ValueError("Target in source")
    return train, val, tests


def training_batches(x, staged):
    """Keep the seeded CPU permutation, copy indices once and gather on CUDA."""
    indices = torch.randperm(len(x))
    if staged:
        yield from x.index_select(0, indices.to(x.device)).split(64)
    else:
        for ids in indices.split(64):
            yield x[ids]


def validation_loss(net, y):
    """Synchronize once, then retain the original Python double summation order."""
    totals = torch.stack([(net(b) - b).square().sum() for b in y.split(64)])
    return sum(totals.tolist()) / y.numel()


def fit(
    key, machine, device, target="id_04", seed=42, root=ROOT, extract=feature, memory_fraction=0.2
):
    seed_everything(seed)
    train, val, tests = fold(machine, target)
    folder = root / f"{key}_{machine}_{target}_{seed}"
    _, features, arch = REG[key]
    cfg = FeatureConfig(**{"n_mels": 128, **features})
    spec = dict(
        variant=key,
        machine=machine,
        arch=arch,
        features=cfg.model_dump(),
        train=train,
        val=val,
        seed=seed,
        folds=digest(FOLDS.read_bytes()),
        epochs=100,
        patience=10,
        batch=64,
        lr=0.001,
        device=str(device),
        torch=str(torch.__version__),
        runner=digest(Path(__file__).read_bytes()),
        model=digest(Path("ml/src/pulsecheck_ml/models/spatial.py").read_bytes()),
    )
    if root != ROOT:
        spec.update(
            target=target, matrix_sha=digest(Path(__file__).with_name("matrix.py").read_bytes())
        )
    elif (folder / "result.json").exists():
        old = json.loads((folder / "run.json").read_text())
        if old["runner"] == "dc21fd34da692659feb522346830df60773e85f5272c544345a81aa515a93037":
            spec["runner"] = old["runner"]
    staged = device.type == "cuda" and memory_fraction >= 0.5
    if root != ROOT:
        spec.update(memory_fraction=memory_fraction, staged=staged)
    fingerprint = digest(json.dumps(spec, sort_keys=True).encode())
    prior_hash = None
    if folder.exists():
        old = json.loads((folder / "run.json").read_text())
        if old["hash"] != fingerprint:
            # Allow only the pre-staging runner, with all learning settings identical.
            previous_spec = {
                k: v for k, v in spec.items() if k not in ("memory_fraction", "staged")
            }
            previous_spec.update(
                runner="bee445328ebdc7587c3b0876a01f8fd92440838fa4692d08d9bc22d090ab5779",
                matrix_sha="2f69aac7541d19d97576d45a3eaed4bacde1e683cdb50b644e645953c0f12bc4",
            )
            prior_hash = digest(json.dumps(previous_spec, sort_keys=True).encode())
            if old["hash"] != prior_hash or root == ROOT:
                raise ValueError("Existing config mismatch")
        else:
            prior_hash = old.get("resumed_from")
        if (folder / "result.json").exists():
            return
    folder.mkdir(exist_ok=True, parents=True)
    spec.update(
        hash=fingerprint,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    if prior_hash:
        spec["resumed_from"] = prior_hash
    (folder / "run.json").write_text(json.dumps(spec, indent=2))
    print("Preparing", folder)
    raw = np.stack([extract(p, cfg) for p in train])
    mu = raw.mean((0, 2), dtype=np.float64).astype("f")[:, None]
    sd = raw.std((0, 2), dtype=np.float64).clip(0.001).astype("f")[:, None]

    def batch(values):
        return torch.from_numpy(np.concatenate([patches((a - mu) / sd)[0] for a in values]))[
            :, None
        ].to(device)

    x = batch(raw)
    del raw
    y = batch(extract(p, cfg) for p in val)
    feature.cache_clear()
    net = SpatialAE(**arch).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    history = []
    best = 0
    start = time.perf_counter()
    resume = folder / "resume.pt"
    previous = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["hash"] != fingerprint and not (prior_hash and state["hash"] == prior_hash):
            raise ValueError("Checkpoint configuration mismatch")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["rng"])
        history, best, previous = state["history"], state["best"], state["elapsed"]
    for epoch in range(len(history) + 1, 101):
        if history and len(history) - best >= 10:
            break
        net.train()
        for b in training_batches(x, staged):
            opt.zero_grad()
            (net(b) - b).square().mean().backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            loss = validation_loss(net, y)
        if not np.isfinite(loss):
            raise ValueError("Nonfinite validation")
        if not history or loss < min(history):
            best = epoch
            torch.save(
                dict(weights=net.state_dict(), mu=torch.tensor(mu), sd=torch.tensor(sd)),
                folder / "best.pt",
            )
        history.append(loss)
        (folder / "history.json").write_text(json.dumps(history))
        if root != ROOT:
            temporary = folder / "resume.tmp"
            torch.save(
                dict(
                    hash=fingerprint,
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    history=history,
                    best=best,
                    rng=torch.get_rng_state(),
                    elapsed=previous + time.perf_counter() - start,
                ),
                temporary,
            )
            temporary.replace(resume)
            if (root / "PAUSE").exists():
                raise InterruptedError("Paused at an epoch boundary")
        if epoch % 10 == 0:
            print(key, machine, epoch, loss, best)
        if epoch - best >= 10:
            break
    seconds = previous + time.perf_counter() - start
    del x, y, opt
    net.load_state_dict(torch.load(folder / "best.pt", weights_only=True)["weights"])
    with torch.inference_mode():
        scores = [
            float((net(b) - b).square().mean())
            for path in tests
            for b in [batch([extract(path, cfg)])]
        ]
    with (folder / "scores.csv").open("w", newline="") as f:
        csv.writer(f).writerows(
            [["path", "label", "mean"], *zip(tests, tests.values(), scores, strict=True)]
        )
    result = dict(
        variant=key,
        machine=machine,
        hash=fingerprint,
        epochs=len(history),
        best=best,
        loss=min(history),
        seconds=seconds,
        auc=roc_auc_score(list(tests.values()), scores),
        pauc=roc_auc_score(list(tests.values()), scores, max_fpr=0.1),
    )
    print(result)
    temp = folder / "result.tmp"
    temp.write_text(json.dumps(result))
    temp.replace(folder / "result.json")
    resume.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    seed_everything(42)
    device = prepare_device(parser.parse_args().device, 0.2)
    for machine in ["pump", "fan"]:
        for key in ["V2", "V3.1"]:
            fit(key, machine, device)
