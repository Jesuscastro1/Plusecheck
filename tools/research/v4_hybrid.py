"""Equal-weight cosine hybrids on two inspected units. No test fitting."""

import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from v4_models import SOURCE, SUMMARY, key, metrics

FOLDS = Path("ml/data/manifests/attempt4-folds.csv")
EMB = Path("ml/data/interim/beats_iter3_plus_as2m.npz")
HISTORY = Path("docs/phases/attempt4/A-metrics.json")
LEGS = ("spectral_cosine", "latent_cosine", "beats")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    start = perf_counter()
    history = json.loads(HISTORY.read_text())
    if history["folds_sha256"] != sha(FOLDS):
        raise ValueError("Unexpected split")
    prior = {
        (r["machine_type"], r["mode"]): r["roc_auc"]
        for r in history["rows"]
        if r["target"] == "id_04" and r["variant"] == "beats_knn1"
    }
    with FOLDS.open() as f:
        folds = [r for r in csv.DictReader(f) if r["target"] == "id_04"]
    with np.load(EMB, allow_pickle=False) as archive:
        paths = archive["paths"]
        vectors = dict(zip(paths, archive["emb"], strict=True))
        if len(paths) != len(vectors):
            raise ValueError("Repeated embedding path")
    with SUMMARY.open() as f:
        reference = {key(r): float(r["auc"]) for r in csv.DictReader(f) if r["k"] == "5"}
    scores = defaultdict(dict)
    with SOURCE.open() as f:
        for r in csv.DictReader(f):
            if r["method"] not in LEGS[:2] or r["k"] != "5":
                continue
            entries = scores[key(r)]
            if r["path"] in entries:
                raise ValueError("Duplicate prediction")
            entries[r["path"]] = (int(r["label"]), float(r["score"]))
    results = defaultdict(list)
    differences = []
    for machine in ("fan", "pump"):
        rows = [r for r in folds if r["machine_type"] == machine]
        queries = {
            r["path"]: int(r["label"] == "abnormal") for r in rows if r["role"] == "target_test"
        }
        if len(queries) != 208 or sum(queries.values()) != 100:
            raise ValueError("Unexpected query cohort")
        features = np.stack([vectors[p] for p in queries])
        for draw in range(5):
            bank = [r for r in rows if r["role"] == "enroll" and r["draw"] == str(draw)]
            refs = sorted(bank, key=lambda r: int(r["rank"]))[:5]
            keys = {r["path"] for r in refs}
            if (
                len(keys) != 5
                or keys.intersection(queries)
                or any(r["label"] != "normal" for r in refs)
            ):
                raise ValueError("Invalid bank")
            beats = cdist(features, np.stack([vectors[p] for p in sorted(keys)]), "cosine").min(
                axis=1
            )
            for variant in ("V2", "V3.1"):
                legs = {"beats": beats}
                for method in LEGS[:2]:
                    row = scores[variant, method, machine, draw]
                    if {p: value[0] for p, value in row.items()} != queries:
                        raise ValueError("Queries differ")
                    legs[method] = np.array([row[p][1] for p in queries])
                for size in (1, 2, 3):
                    for group in combinations(LEGS, size):
                        blended = np.mean([legs[name] for name in group], axis=0)
                        if not np.all((blended >= -1e-6) & (blended <= 2.000001)):
                            raise ValueError("Invalid cosine distances")
                        m = metrics(
                            {p: (queries[p], s) for p, s in zip(queries, blended, strict=True)}
                        )
                        if size == 1:
                            expected = (
                                prior[machine, f"enroll_k5_d{draw}"]
                                if group[0] == "beats"
                                else reference[variant, group[0], machine, draw]
                            )
                            differences.append(abs(m["auc"] - expected))
                        results[variant, "+".join(group), machine].append(m)
    if max(differences) > 1 / 10800 + 1e-10:
        raise ValueError(f"Historical mismatch: {max(differences)}")
    summary = []
    for variant, group in sorted({k[:2] for k in results}):
        units = {}
        for machine in ("fan", "pump"):
            draws = results[variant, group, machine]
            units[machine] = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}
        macro = {k: float(np.mean([u[k] for u in units.values()])) for k in units["fan"]}
        summary.append(
            dict(
                variant=variant,
                group=group,
                units=units,
                macro=macro,
                worst_auc=min(u["auc"] for u in units.values()),
            )
        )
        print(
            variant,
            group,
            *[round(u["auc"], 4) for u in (*units.values(), macro)],
            round(macro["sensitivity_at_5pct"], 4),
        )
    report = dict(
        experiment_id="v4-hybrid-cosine",
        agent=4,
        hypothesis="Equal-weight distances improve ranking over individual cosine scores",
        git_commit="b7236529186af4969694fa58a2d613bc6977c717",
        hashes={p.name: sha(p) for p in (FOLDS, EMB, SOURCE, SUMMARY, HISTORY)},
        dataset="MIMII +6 dB",
        split="attempt4 development id_04 fan and pump",
        training="archived screen and frozen BEATs only",
        seed=42,
        enrollment="K5 draws 0-4",
        preprocessing="standardized log Mel for DSP and CNN, cached BEATs embeddings",
        architecture="V2 / V3.1 spatial AE, BEATs iter3 plus AS2M; cosine nearest",
        metrics=list(summary[0]["macro"]),
        runtime_s=perf_counter() - start,
        memory_bytes=None,
        historical_max_auc_delta=max(differences),
        results=summary,
        limitations="Only two inspected machines, no operational cutoff or session guarantees.",
        recommendation="Retain statistical control until independent validation.",
        reproduce="python tools/research/v4_hybrid.py",
    )
    Path("experiments/v4/hybrid.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Max historical delta", max(differences))


if __name__ == "__main__":
    main()
