"""Single supervisor, durable job state and bounded parallel CPU work."""

import argparse
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from filelock import FileLock

from .benchmark import benchmark
from .runtime import ROLES, ROOT, STATE, experiment, infer, memory, oom, unload


def training(machine: str, folder: Path) -> str:
    import gc

    unload()
    if memory()["vram_free"] < 1536:
        raise MemoryError("Less than 1536 MiB free after unloading Qwen")

    import torch
    import yaml
    from pulsecheck_ml.training.train import TrainingConfig, run_training

    if machine not in ("fan", "pump") or not torch.cuda.is_available():
        raise ValueError("Require fan or pump and CUDA-enabled PyTorch")
    config = yaml.safe_load(Path("ml/configs/baseline_ae.yaml").read_text())
    try:
        for batch in (32, 16, 8, 4, 2, 1):
            config.update(device="cuda", batch_size=batch, output=folder / str(batch))
            try:
                return str(run_training(TrainingConfig.model_validate(config), machine))
            except (RuntimeError, MemoryError) as exc:
                if not isinstance(exc, MemoryError) and not oom(str(exc)):
                    raise
                with (folder / "oom.log").open("a") as log:
                    print(batch, exc, file=log)
            gc.collect()
            torch.cuda.empty_cache()
        raise MemoryError("Training exhausted batch retries")
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def execute(job: int, kind: str, value: str, attempt: int) -> Any:
    if kind in ROLES:
        return infer(kind, value)
    if kind == "fft":
        return experiment(int(value))
    if kind == "train":
        folder = STATE / "runs" / str(job) / str(attempt)
        folder.mkdir(parents=True, exist_ok=True)
        return training(value, folder)
    raise ValueError("Unapproved task")


def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, isolation_level=None)
    db.execute("""CREATE TABLE IF NOT EXISTS jobs(
        id INTEGER PRIMARY KEY,kind TEXT,value TEXT,status TEXT DEFAULT 'pending',
        attempts INTEGER DEFAULT 0,result TEXT,updated TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return db


def ready(kind: str, resources: dict[str, int], cpu: int, busy: bool) -> bool:
    available = resources["ram_free"] - cpu * 256
    if kind == "fft":
        return cpu < 3 and available >= 1792
    if busy:
        return False
    if kind == "train":
        return cpu == 0 and available >= 3072
    return available >= 2560 and resources["vram_free"] >= 512


def record(db: sqlite3.Connection, active: dict[Future[Any], tuple[int, str]]) -> None:
    """Save every finished job and drop it from the active set."""
    for future in list(active):
        if not future.done():
            continue
        job, kind = active.pop(future)
        try:
            result = json.dumps(future.result())
            status = "done"
        except Exception as exc:
            result = repr(exc)
            status = "failed"
        db.execute(
            "UPDATE jobs SET status=?,result=?,updated=CURRENT_TIMESTAMP WHERE id=?",
            (status, result, job),
        )
        print(job, kind, status, flush=True)


def serve(db: sqlite3.Connection, once: bool) -> None:
    """Run queued jobs. Ctrl+C starts no new job, then waits for and saves running ones."""
    db.execute("""UPDATE jobs SET status=CASE WHEN attempts>=3 THEN 'failed' ELSE 'pending' END,
        result='Interrupted' WHERE status='running'""")
    active: dict[Future[Any], tuple[int, str]] = {}
    with ThreadPoolExecutor(4) as pool:
        try:
            schedule(db, once, pool, active)
        except KeyboardInterrupt:
            if active:
                print("Stopping. Waiting for running jobs to finish.", flush=True)
            pool.shutdown(wait=True)
            record(db, active)
            raise


def schedule(
    db: sqlite3.Connection,
    once: bool,
    pool: ThreadPoolExecutor,
    active: dict[Future[Any], tuple[int, str]],
) -> None:
    while True:
        record(db, active)
        pending = db.execute(
            "SELECT id,kind,value,attempts FROM jobs WHERE status='pending' ORDER BY id"
        ).fetchall()
        if not pending and not active and once:
            return
        if pending:
            try:
                resources = memory()
            except Exception as exc:
                print("Resource probe failed", exc, flush=True)
                time.sleep(15)
                continue
            cpu = sum(k == "fft" for _, k in active.values())
            busy = len(active) > cpu
            for job, kind, value, attempt in pending:
                if any(k == "train" for _, k in active.values()):
                    break
                if not ready(kind, resources, cpu, busy):
                    if kind == "train":
                        break
                    continue
                db.execute(
                    "UPDATE jobs SET status='running',attempts=attempts+1,"
                    "updated=CURRENT_TIMESTAMP WHERE id=?",
                    (job,),
                )
                active[pool.submit(execute, job, kind, value, attempt + 1)] = (job, kind)
                if kind == "fft":
                    cpu += 1
                else:
                    busy = True
        time.sleep(0.5 if active else 5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["run", "drain", "benchmark", "status", *ROLES, "fft", "train"]
    )
    parser.add_argument("value", nargs="?")
    args = parser.parse_args()
    os.chdir(ROOT)
    STATE.mkdir(exist_ok=True)
    db = connect(STATE / "queue.sqlite")
    if args.action == "status":
        for row in db.execute("SELECT id,kind,status,attempts,result FROM jobs ORDER BY id"):
            print(*row)
    elif args.action in ("run", "drain", "benchmark"):
        with FileLock(str(STATE / "worker.lock"), timeout=0):
            if args.action == "benchmark":
                benchmark()
            else:
                serve(db, args.action == "drain")
    else:
        if not args.value or (args.action == "train" and args.value not in ("fan", "pump")):
            parser.error("Supply a prompt, FFT seed or machine (fan/pump)")
        print(
            db.execute(
                "INSERT INTO jobs(kind,value) VALUES (?,?)", (args.action, args.value)
            ).lastrowid
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
