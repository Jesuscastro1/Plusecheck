"""Rerun historical code with isolated outputs and original read-only input roots."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / ".cache/v42/replay"


def main():
    path = DEST / "experiments/v41"
    path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for name in ("cache", "study", "validation", "robustness"):
        shutil.copyfile(ROOT / "experiments/v41" / f"{name}.py", path / f"{name}.py")
        extra = ["--candidate", ".cache/v41/candidate.jsonl"] if name == "validation" else []
        cmd = [sys.executable, "-u", "-m", "experiments.v41." + name, *extra]
        print(name, flush=True)
        with (DEST / f"{name}.log").open("w") as log:
            subprocess.run(cmd, cwd=DEST, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
