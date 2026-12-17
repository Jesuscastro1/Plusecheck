import csv
from pathlib import Path

import pytest
from pulsecheck_ml.evaluation.attempt4 import FOLD_FIELDS, score_file


def _write(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_score_file_checks_coverage_and_scores(tmp_path: Path) -> None:
    clips = [(f"n{i}.wav", "normal") for i in range(6)] + [
        (f"a{i}.wav", "abnormal") for i in range(4)
    ]
    folds = tmp_path / "folds.csv"
    _write(
        folds,
        FOLD_FIELDS,
        [
            {
                "machine_type": "fan",
                "target": "id_00",
                "role": "target_test",
                "path": p,
                "label": label,
                "draw": "",
                "rank": "",
            }
            for p, label in clips
        ],
    )
    fields = ["variant", "machine_type", "target", "mode", "path", "score"]
    scores = tmp_path / "scores.csv"
    rows = [
        {
            "variant": "v",
            "machine_type": "fan",
            "target": "id_00",
            "mode": "zero_shot",
            "path": p,
            "score": float(label == "abnormal") + i * 0.01,
        }
        for i, (p, label) in enumerate(clips)
    ]
    _write(scores, fields, rows)
    report = score_file(folds, scores)
    assert report["rows"][0]["roc_auc"] == 1.0
    assert report["rows"][0]["tpr_at_fpr_0_1"] == 1.0
    _write(scores, fields, rows[:-1])
    with pytest.raises(ValueError, match="test clips differ"):
        score_file(folds, scores)
