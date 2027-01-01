"""Reproducible, synthetic local workload. All memory figures in MiB."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from .runtime import STATE, experiment, infer, memory, unload


def benchmark() -> None:
    path = STATE / ("benchmark-" + str(time.time_ns()) + ".jsonl")
    with path.open("x", encoding="utf8") as file:

        def record(**values: object) -> None:
            row = json.dumps(dict(time=datetime.now(UTC).isoformat(), memory=memory(), **values))
            print(row, flush=True)
            print(row, file=file, flush=True)

        unload()
        record(stage="baseline")
        for stage in ["cold", "warm"]:
            start = time.perf_counter()
            answer = infer(
                "dsp", "Explain in 100 words how to measure the spectral peak of a tone."
            )
            record(
                stage=stage,
                wall=time.perf_counter() - start,
                model=answer["model"],
                ctx=answer["context_size"],
                tokens=answer["eval_count"],
                tps=answer["eval_count"] * 1e9 / answer["eval_duration"],
                retries=answer["retries"],
            )
        unload()
        for workers in (1, 3):
            with ThreadPoolExecutor(workers) as pool:
                start = time.perf_counter()
                results = list(pool.map(experiment, range(6)))
                record(
                    stage="cpu",
                    workers=workers,
                    jobs_per_second=6 / (time.perf_counter() - start),
                    results=results,
                )
