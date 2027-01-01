"""Re-score a finished run's test recordings from its checkpoint; report per family/ID/split.

Uses only artifacts written at training time (best.pt, training-only normalization in
results.json, feature-config.json) and the manifest pinned by hash. Test recordings
are scored, never fitted. Fails if re-scored values drift from the stored scores.json.
Clips added by a verified manifest extension have no stored score to compare against;
the report counts them as `clips_without_stored_score`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pulsecheck_dsp.config import FeatureConfig
from pulsecheck_ml.data.dataset import Standardization
from pulsecheck_ml.data.download import checksum
from pulsecheck_ml.data.manifest import read_manifest, resolve_recording
from pulsecheck_ml.evaluation.metrics import binary_metrics
from pulsecheck_ml.models.conv_ae import ConvAutoencoder
from pulsecheck_ml.training.train import score_recording


def check_extension(trained: Path, current: Path, expected_sha256: str) -> set[str]:
    """Prove `current` keeps every train/validation assignment of the run's own manifest.

    Returns the paths of the trained manifest's test rows (the original test subset).
    """
    if checksum(trained) != expected_sha256:
        raise ValueError("--trained-manifest is not the manifest this run was trained on")
    old = {row.path: row for row in read_manifest(trained)}
    new = {row.path: row for row in read_manifest(current)}
    for path, row in old.items():
        moved = new.get(path)
        if moved is None or moved.source_sha256 != row.source_sha256 or moved.split != row.split:
            raise ValueError(f"Evaluation manifest changes an assignment: {path}")
    return {path for path, row in old.items() if row.split.startswith("test_")}


def evaluate_run(
    run: Path,
    manifest: Path,
    audio_root: Path,
    tolerance: float,
    trained_manifest: Path | None = None,
    original_test_only: bool = False,
) -> dict[str, Any]:
    if original_test_only and trained_manifest is None:
        raise ValueError("--original-test-only requires --trained-manifest")
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    original_tests: set[str] | None = None
    if trained_manifest is not None:
        original_tests = check_extension(trained_manifest, manifest, results["manifest_sha256"])
    elif checksum(manifest) != results["manifest_sha256"]:
        raise ValueError(
            "Manifest differs from the one this run was trained on. Pass that file as --manifest, "
            "or as --trained-manifest to score a verified extension of it"
        )
    features = FeatureConfig.model_validate(results["feature_config"])
    stats = Standardization(
        np.asarray(results["normalization"]["mean"], dtype=np.float32),
        np.asarray(results["normalization"]["std"], dtype=np.float32),
    )
    if results["normalization"]["fit_split"] != "train_normal_only":
        raise ValueError("Run normalization was not fitted on training normals only")
    channels = results["training_config"].get("model_channels", [8, 4])
    model = ConvAutoencoder(channels)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    machine = results["model"].removeprefix("conv_ae_")
    stored = {
        row["path"]: row["score"]
        for row in json.loads((run / "scores.json").read_text(encoding="utf-8"))
    }
    rows = [
        r
        for r in read_manifest(manifest)
        if r.machine_type == machine
        and r.split.startswith("test_")
        and (not original_test_only or original_tests is None or r.path in original_tests)
    ]
    if not rows:
        raise ValueError(f"Manifest has no test recordings for {machine}")
    unstored = {r.path for r in rows if r.path not in stored}
    if unstored and (original_tests is None or unstored & original_tests):
        raise ValueError("scores.json is missing recordings this run was tested on")
    scored, max_drift = [], 0.0
    for row in rows:
        score = score_recording(model, resolve_recording(audio_root, row), features, stats)
        if row.path in stored:
            max_drift = max(
                max_drift, abs(score - stored[row.path]) / max(abs(stored[row.path]), 1e-12)
            )
        scored.append((row, score))
    if max_drift > tolerance:
        raise ValueError(f"Re-scored values drift from scores.json (max rel {max_drift:.2e})")
    table = []
    for split in sorted({r.split for r, _ in scored}):
        for machine_id in sorted({r.machine_id for r, _ in scored if r.split == split}):
            group = [(r, s) for r, s in scored if r.split == split and r.machine_id == machine_id]
            table.append(
                {
                    "machine_type": machine,
                    "machine_id": machine_id,
                    "split": split,
                    **binary_metrics(
                        [int(r.label == "abnormal") for r, _ in group], [s for _, s in group]
                    ),
                }
            )
    return {
        "run": run.name,
        "model_channels": channels,
        "checkpoint_sha256": checksum(run / "best.pt"),
        "manifest_sha256": results["manifest_sha256"],
        "evaluation_manifest_sha256": checksum(manifest),
        "test_set": "original" if original_test_only else "evaluation_manifest",
        "max_relative_drift_vs_scores_json": max_drift,
        "clips_without_stored_score": len(unstored),
        "rows": table,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("ml/data/manifests/splits.csv"))
    parser.add_argument(
        "--trained-manifest",
        type=Path,
        help="The manifest the run was trained on, when --manifest extends it",
    )
    parser.add_argument(
        "--original-test-only",
        action="store_true",
        help="Score only the trained manifest's test clips (requires --trained-manifest)",
    )
    parser.add_argument("--audio-root", type=Path, default=Path("ml/data/raw/mimii"))
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()
    if args.original_test_only and not args.trained_manifest:
        parser.error("--original-test-only requires --trained-manifest")
    try:
        reports = [
            evaluate_run(
                run,
                args.manifest,
                args.audio_root,
                args.tolerance,
                args.trained_manifest,
                args.original_test_only,
            )
            for run in args.runs
        ]
    except ValueError as error:
        parser.error(str(error))
    text = json.dumps(reports, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
