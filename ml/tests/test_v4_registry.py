"""Keep V4 experiment evidence discoverable without storing raw scores."""

import json
from pathlib import Path


def test_v4_registry() -> None:
    records = sorted((Path(__file__).resolve().parents[2] / "experiments/v4").glob("*.json"))
    assert records
    ids = set()
    for path in records:
        row = json.loads(path.read_text(encoding="utf8"))
        assert row["experiment_id"] not in ids
        ids.add(row["experiment_id"])
        for key in (
            "experiment_id",
            "agent",
            "hypothesis",
            "dataset",
            "split",
            "training",
            "seed",
            "enrollment",
            "preprocessing",
            "architecture",
            "metrics",
            "recommendation",
        ):
            assert key in row, (path, key)
        for variants in (
            "git_commit git",
            "memory_peak memory_bytes memory_mb memory",
            "runtime_s runtime_ms",
            "results personalized",
            "failures limitations failure_cases",
            "reproduce reproduction command",
        ):
            assert any(k in row for k in variants.split()), (path, variants)
