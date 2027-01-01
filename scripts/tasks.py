"""Cross-platform tasks with UTC audit logs; no shell command interpolation."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "lint": [["ruff", "check", "."], ["ruff", "format", "--check", "."], ["pnpm", "lint"]],
    "typecheck": [["mypy"], ["pnpm", "typecheck"]],
    "test": [["pytest"], ["pnpm", "test"]],
    "build": [["pnpm", "build"]],
    "smoke": [["node", "tools/research/v4_smoke.cjs"]],
    "train": [["pulsecheck-train", "--machine", "fan"], ["pulsecheck-train", "--machine", "pump"]],
}


def executable(name: str) -> str:
    """Find normal installs plus this workspace's optional local tooling."""
    found = shutil.which(name)
    if found:
        return found
    candidates = [ROOT / ".venv" / "Scripts" / f"{name}.exe"]
    if name == "pnpm":
        candidates.append(ROOT / ".tools" / "node" / "node_modules" / ".bin" / "pnpm.cmd")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"Missing {name}. See README setup instructions.")


def run(command: list[str], log_dir: Path, index: int) -> int:
    started = datetime.now(UTC).isoformat()
    print(f"[{started}] {' '.join(command)}", flush=True)
    environment = os.environ.copy()
    environment["PATH"] = (
        str(Path(sys.executable).parent)
        + os.pathsep
        + str(ROOT / ".tools" / "node" / "node_modules" / ".bin")
        + os.pathsep
        + environment.get("PATH", "")
    )
    node_dir = Path(environment.get("ProgramFiles", "C:/Program Files")) / "nodejs"
    if node_dir.is_dir():
        environment["PATH"] = str(node_dir) + os.pathsep + environment.get("PATH", "")
    try:
        result = subprocess.run(
            [executable(command[0]), *command[1:]],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        output, code = result.stdout + result.stderr, result.returncode
    except OSError as exc:
        output, code = str(exc), 127
    (log_dir / f"{index:02d}-{command[0]}.txt").write_text(output, encoding="utf-8")
    with (log_dir / "commands.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "started_utc": started,
                    "ended_utc": datetime.now(UTC).isoformat(),
                    "command": command,
                    "exit_code": code,
                }
            )
            + "\n"
        )
    encoding = sys.stdout.encoding or "utf-8"
    print(output.encode(encoding, errors="backslashreplace").decode(encoding), flush=True)
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*TASKS, "check", "dev", "export", "seed-demo", "local-ai"])
    parser.add_argument(
        "--record",
        action="store_true",
        help="Write milestone evidence to tracked docs/verification instead of ignored .cache",
    )
    parser.add_argument(
        "--local-log", action="store_true", help="Deprecated: ignored .cache is now the default"
    )
    args = parser.parse_args()
    if args.task == "local-ai":
        return subprocess.call([sys.executable, "-m", "local_ai", "run"], cwd=ROOT)
    if args.task == "dev":
        # The server prints the required loud VM reminder before it accepts requests.
        try:
            return subprocess.call([sys.executable, "-m", "app.server"], cwd=ROOT)
        except KeyboardInterrupt:
            return 130
    if args.task in {"export", "seed-demo"}:
        print(f"'{args.task}' is not implemented yet; consult docs/phases/phase-1-report.md.")
        return 2
    if args.record and args.local_log:
        parser.error("Choose either --record or --local-log")
    log_root = ROOT / ("docs" if args.record else ".cache") / "verification"
    log_dir = log_root / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    log_dir.mkdir(parents=True)
    tasks = ["lint", "typecheck", "test"] if args.task == "check" else [args.task]
    commands = [command for task in tasks for command in TASKS[task]]
    codes = [run(command, log_dir, index) for index, command in enumerate(commands, 1)]
    print(f"Evidence: {log_dir.relative_to(ROOT)}")
    return int(any(codes))


if __name__ == "__main__":
    sys.exit(main())
