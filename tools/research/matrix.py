"""Single-worker development matrix. Never select or evaluate a confirmation unit."""

import argparse
import csv
import json
import socket
import time
from pathlib import Path

import numpy as np
from full_source import ROOT, fit
from pulsecheck_ml.training.loop import prepare_device, seed_everything
from screen import REG, digest, feature

BASE = Path("ml/artifacts/matrix")
PREVIOUS = {"V2", "V3.1"}


def jobs():
    for name in ["V2", "V3.1", *(v for v in REG if v not in PREVIOUS)]:
        for unit in ["id_00", "id_02", "id_04"]:
            for seed in (42, 1337, 2026):
                for family in ("fan", "pump"):
                    yield name, family, unit, seed


def location(job):
    key, _, target, seed = job
    root = ROOT if key in PREVIOUS and target == "id_04" and seed == 42 else BASE
    return root / "{}_{}_{}_{}".format(*job)


def cached(path, cfg):
    folder = BASE / "features" / cfg.fingerprint()
    folder.mkdir(parents=True, exist_ok=True)
    item = folder / (digest(path.encode()) + ".npy")
    if not item.exists():
        temp = item.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.save(f, feature(path, cfg), allow_pickle=False)
        temp.replace(item)
    return np.load(item, allow_pickle=False)


def status(active=None):
    rows = []
    for job in jobs():
        result = location(job) / "result.json"
        if result.exists():
            record = json.loads(result.read_text())
            rows.append(dict(**record, target=job[2], seed=job[3]))
    state = dict(total=len(list(jobs())), finished=len(rows), active=active, updated=time.time())
    tmp = BASE / "status.tmp"
    tmp.write_text(json.dumps(state))
    tmp.replace(BASE / "status.json")
    if rows:
        tmp = BASE / "metrics.tmp"
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(BASE / "metrics.csv")
    print(state, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--memory-fraction", type=float, default=0.2)
    args = parser.parse_args()
    BASE.mkdir(parents=True, exist_ok=True)
    with socket.socket() as lock:
        lock.bind(("127.0.0.1", 49483))
        seed_everything(42)
        if not 0 < args.memory_fraction <= 1:
            parser.error("memory fraction must be in (0, 1]")
        device = prepare_device(args.device, args.memory_fraction)
        print("Device", device, "allocator fraction", args.memory_fraction, flush=True)
        n = 0
        for job in jobs():
            if (BASE / "PAUSE").exists() or (args.limit is not None and n >= args.limit):
                break
            folder = location(job)
            if (folder / "result.json").exists():
                continue
            status(job)
            key, family, target, seed = job
            try:
                fit(key, family, device, target, seed, folder.parent, cached, args.memory_fraction)
            except InterruptedError:
                if (BASE / "PAUSE").exists():
                    break
                raise
            n += 1
        status()


if __name__ == "__main__":
    main()
