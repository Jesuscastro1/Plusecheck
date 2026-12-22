"""Run from repository root. Each completed run is immutable."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_dsp.pipeline import features_from_wav
from pulsecheck_dsp.windows import patches
from pulsecheck_ml.models.spatial import SpatialAE
from sklearn.metrics import roc_auc_score

ROOT = Path("ml/data/raw/mimii")
OUT = Path("ml/artifacts/screen")
REG = json.loads(Path("experiments/phase-2/registry.json").read_text())
FOLDS = Path("ml/data/manifests/attempt4-folds.csv")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def roles(machine, target):
    if (
        digest(FOLDS.read_bytes())
        != "38b6fcb89e6ffd0b7fbed242f358232bf954547829808e399fb50d8cd48060b1"
    ):
        raise ValueError("Fold manifest changed")
    with FOLDS.open() as f:
        rows = [
            r for r in csv.DictReader(f) if r["machine_type"] == machine and r["target"] == target
        ]

    def source(role, n):
        paths = [r["path"] for r in rows if r["role"] == role and r["label"] == "normal"]
        return [
            p
            for unit in sorted({p.split("/")[2] for p in paths})
            for p in sorted(
                (x for x in paths if x.split("/")[2] == unit), key=lambda x: digest(x.encode())
            )[:n]
        ]

    train = source("reference_train", 32)
    val = source("reference_validation", 8)
    tests = {r["path"]: int(r["label"] == "abnormal") for r in rows if r["role"] == "target_test"}
    if len(set(train + val + list(tests))) != 288 or len(tests) != 208:
        raise ValueError("Unexpected fold")
    return train, val, tests


@lru_cache(650)
def feature(path, cfg):
    return features_from_wav(ROOT / path, cfg)


def run(key, machine, target, seed, device):
    parent, params, arch = REG[key]
    cfg = FeatureConfig(**{"n_mels": 128, **params})
    dest = OUT / f"{key}_{machine}_{target}_{seed}"
    train, val, tests = roles(machine, target)
    settings = dict(
        variant=key,
        machine=machine,
        target=target,
        seed=seed,
        arch=arch,
        features=cfg.model_dump(),
        folds=digest(FOLDS.read_bytes()),
        train=train,
        val=val,
        epochs=4,
        batch=64,
        lr=0.001,
        device=device,
        torch=str(torch.__version__),
        model_sha=digest(Path("ml/src/pulsecheck_ml/models/spatial.py").read_bytes()),
        runner_sha=digest(Path(__file__).read_bytes()),
    )
    fingerprint = digest(json.dumps(settings, sort_keys=True).encode())
    if (dest / "run.json").exists():
        if json.loads((dest / "run.json").read_text())["hash"] != fingerprint:
            raise ValueError("Use a separate output root for changed configuration")
        if (dest / "result.json").exists():
            return
    dest.mkdir(parents=True, exist_ok=True)
    settings.update(
        hash=fingerprint,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    (dest / "run.json").write_text(json.dumps(settings, indent=2))
    print("Training", dest)
    torch.manual_seed(seed)
    model = SpatialAE(**arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    raw = np.stack([feature(p, cfg) for p in train])
    mu = raw.mean((0, 2), dtype=np.float64).astype("f")[:, None]
    sd = raw.std((0, 2), dtype=np.float64).clip(0.001).astype("f")[:, None]

    def batch(paths):
        return torch.from_numpy(
            np.concatenate([patches((feature(p, cfg) - mu) / sd)[0] for p in paths])
        )[:, None].to(device)

    x, y = batch(train), batch(val)
    history = []
    start = time.perf_counter()
    for _ in range(4):
        model.train()
        for ids in torch.randperm(len(x)).split(64):
            b = x[ids]
            opt.zero_grad()
            (model(b) - b).square().mean().backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = sum(float((model(b) - b).square().sum()) for b in y.split(64)) / y.numel()
        if not history or loss < min(history):
            torch.save(
                dict(weights=model.state_dict(), mu=torch.tensor(mu), sd=torch.tensor(sd)),
                dest / "best.pt",
            )
        history.append(loss)
    elapsed = time.perf_counter() - start
    model.load_state_dict(torch.load(dest / "best.pt", weights_only=True)["weights"])
    scores = []
    with torch.inference_mode():
        for path, label in tests.items():
            b = batch([path])
            z = model.encode(b)
            e = (model.decode(z) - b).square()[:, 0]
            pe = e.mean((1, 2))
            scores.append(
                [
                    path,
                    label,
                    float(e.mean()),
                    float(pe.topk(3).values.mean()),
                    float(pe.max()),
                    float(pe.quantile(0.95)),
                    float((z == 0).float().mean()),
                    *[float(a.mean()) for a in e.tensor_split(3, dim=1)],
                ]
            )
    with (dest / "scores.csv").open("w", newline="") as f:
        csv.writer(f).writerows(
            [
                ["path", "label", "mean", "top3", "max", "p95", "zeros", "low", "middle", "high"],
                *scores,
            ]
        )
    result = dict(
        auc=roc_auc_score(list(tests.values()), [s[2] for s in scores]),
        seconds=elapsed,
        validation=history,
        profile=model.profile(cfg.n_mels),
    )
    (dest / "result.json").write_text(json.dumps(result))
    print(dest, result["auc"], elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variants", nargs="*")
    parser.add_argument("--target", choices=["id_00", "id_02", "id_04"], default="id_04")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.2, 0)
    for k in args.variants or REG:
        for m in ("fan", "pump"):
            run(k, m, args.target, args.seed, args.device)
