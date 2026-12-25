"""Reviewed proposals only. Local Ollama, no shell or repository tools."""

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path


def request(task):
    if not isinstance(task, str) or not 0 < len(task) <= 6000:
        raise ValueError("Bounded text task required")
    model = os.getenv("PULSECHECK_QWEN", "pulsecheck-ai")
    if model not in ("pulsecheck-ai", "qwen3:4b", "qwen3.5:4b"):
        raise ValueError("Choose an installed local Qwen model")
    root = Path(".cache/v43")
    root.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        body = dict(
            model=model,
            stream=False,
            think=False,
            format="json",
            keep_alive=0,
            prompt="Return JSON with one key proposal containing plain code. No markdown. " + task,
            options=dict(num_ctx=8192 // (attempt + 1), num_predict=2048, temperature=0.1, seed=42),
        )
        start = time.monotonic()
        status = "failed"
        try:
            with urllib.request.urlopen(
                "http://127.0.0.1:11434/api/generate", json.dumps(body).encode(), timeout=120
            ) as r:
                result = json.loads(json.load(r)["response"])
            if (
                not isinstance(result, dict)
                or not isinstance(result.get("proposal"), str)
                or not result["proposal"].strip()
            ):
                raise ValueError("Invalid proposal")
            status = "ok"
            return result
        except (OSError, ValueError, KeyError):
            if attempt:
                raise
        finally:
            with (root / "qwen.jsonl").open("a") as f:
                print(
                    json.dumps(
                        dict(
                            model=model,
                            attempt=attempt,
                            status=status,
                            seconds=time.monotonic() - start,
                        )
                    ),
                    file=f,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs="?", default="Write one assertion that 2+2 equals 4.")
    print(json.dumps(request(parser.parse_args().task)))
