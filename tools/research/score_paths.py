"""Check archived development labels, orientation and evaluation parity across scoring paths."""

import csv
import json
from collections import defaultdict

import numpy as np
from matrix import BASE
from screen import OUT, roles
from sklearn.metrics import roc_auc_score
from spectral import DEST, UNITS, read, save


def records():
    labels = {unit: roles(*unit)[2] for unit in UNITS}
    for root in (BASE, OUT, OUT.parent / "full-source"):
        for result in sorted(root.glob("*/result.json")):
            run = json.loads((result.parent / "run.json").read_text())
            pair = run["machine"], run.get("target", "id_04")
            if pair not in labels:
                raise ValueError("Unexpected unit")
            truth = labels[pair]
            for file in sorted(result.parent.glob("*.csv")):
                if file.name != "scores.csv" and not file.name.startswith("int8"):
                    continue
                rows = read(file)
                if len(rows) != len(truth) or {r["path"]: int(r["label"]) for r in rows} != truth:
                    raise ValueError("Wrong labels")
                for key in rows[0]:
                    if key in ("path", "label", "mae", "zeros"):
                        continue
                    scores = {r["path"]: float(r[key]) for r in rows}
                    row = check(file, key, truth, scores)
                    if key == "mean":
                        np.testing.assert_allclose(
                            row["auc"], json.loads(result.read_text())["auc"]
                        )
                    yield row
    for file in sorted(OUT.glob("valid-*.csv")):
        truth = labels[file.stem.split("-")[-1], "id_04"]
        rows = read(file)
        for key in rows[0]:
            if key != "path":
                yield check(file, key, truth, {r["path"]: float(r[key]) for r in rows})
    file = OUT / "enrollment_predictions.csv"
    groups = defaultdict(dict)
    with file.open() as stream:
        for r in csv.DictReader(stream):
            k = r["machine"], r["variant"], r["k"], r["draw"], r["method"]
            truth = labels[r["machine"], "id_04"]
            p = r["path"]
            if int(r["label"]) != truth[p] or p in groups[k]:
                raise ValueError("Wrong enrollment label")
            groups[k][p] = float(r["score"])
    for k, scores in groups.items():
        yield check(file, "-".join(k), labels[k[0], "id_04"], scores, k[-1] != "fusion")


def check(file, key, truth, scores, positive=True):
    if set(truth) != set(scores):
        raise ValueError("Missing score")
    s = np.array([scores[p] for p in truth])
    if not np.isfinite(s).all() or (positive and s.min() < -1e-7):
        raise ValueError(f"Invalid scores {key} in {file}")
    y = list(truth.values())
    return dict(
        file=file.as_posix(),
        strategy=key,
        count=len(s),
        minimum=s.min(),
        auc=roc_auc_score(y, s),
        inverted=roc_auc_score(y, 1 - s),
    )


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    rows = list(records())
    save("paths", rows)
    print(len(rows), sum(r["count"] for r in rows))
