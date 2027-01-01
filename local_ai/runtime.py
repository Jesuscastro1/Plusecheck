"""Local-only Ollama calls and fixed experiment entry points."""

import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import psutil

PRIMARY = "pulsecheck-ai"
FALLBACK = "qwen3:4b"
ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".local-ai"
ROLES = (
    "acquisition",
    "enrollment",
    "learned-distances",
    "domain-change",
    "microphone",
    "states",
    "dsp",
    "calibration",
    "validation",
    "customer-ui",
    "documentation-retrieval",
    "browser",
)


def memory() -> dict[str, int]:
    ram = psutil.virtual_memory()
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    total, free = map(int, raw.split(","))
    return dict(
        ram_total=ram.total // 2**20,
        ram_free=ram.available // 2**20,
        vram_total=total,
        vram_free=free,
    )


def api(endpoint: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    url = "http://127.0.0.1:11434/api/" + endpoint
    try:
        with urllib.request.urlopen(
            url, json.dumps(body).encode() if body else None, timeout=600
        ) as r:
            result: dict[str, Any] = json.load(r)
    except urllib.error.HTTPError as err:
        raise RuntimeError(err.read().decode(errors="replace")) from err
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def unload() -> None:
    loaded = [m["name"] for m in api("ps")["models"]]
    for model in (PRIMARY, FALLBACK, "qwen3.5:4b"):
        if model in loaded or model + ":latest" in loaded:
            subprocess.run(["ollama", "stop", model], check=True, timeout=60)
    if api("ps")["models"]:
        raise RuntimeError("Ollama still has resident models")


def oom(error: str) -> bool:
    return any(
        s in error.lower()
        for s in (
            "out of memory",
            "memoryerror",
            "allocate memory",
            "requires more system memory",
            "cudaerrormemoryallocation",
        )
    )


def infer(role: str, prompt: str) -> dict[str, Any]:
    errors: list[str] = []
    for model in (PRIMARY, FALLBACK):
        for ctx in (8192, 4096, 2048):
            try:
                result = api(
                    "generate",
                    dict(
                        model=model,
                        stream=False,
                        think=False,
                        keep_alive="2m",
                        system=f"PulseCheck {role}. State assumptions. Never invent data.",
                        prompt=prompt,
                        options=dict(num_ctx=ctx, num_predict=2048, temperature=0.1, seed=42),
                    ),
                )
                if not result.get("response"):
                    raise RuntimeError("Empty generation")
                result.pop("context", None)
                return dict(result, context_size=ctx, retries=errors)
            except RuntimeError as exc:
                errors.append(str(exc))
                try:
                    unload()
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                    # Another resident model must not prevent a smaller context or the fallback.
                    errors.append(f"Unload failed: {error}")
                if not oom(str(exc)):
                    break
    raise RuntimeError(str(errors))


def experiment(seed: int) -> dict[str, float]:
    """Measure the spectral peak of 64 ten-second noisy synthetic tones."""
    import numpy as np

    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    tone = np.sin(2 * np.pi * 440 * np.arange(160000) / 16000)
    peaks = [
        np.abs(np.fft.rfft(tone + rng.standard_normal(tone.size))).argmax() / 10 for _ in range(64)
    ]
    return dict(seed=seed, mean_hz=float(np.mean(peaks)), seconds=time.perf_counter() - start)
