"""Independent V4.2 development-only replay. Does not import candidate metrics."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import hilbert, welch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ml/data"
UNITS = [f"{m}/id_{n:02}" for m in ("fan", "pump") for n in (0, 2, 4)]
FROZEN = "38b6fcb89e6ffd0b7fbed242f358232bf954547829808e399fb50d8cd48060b1"
BEATS = "96b5c2d49454172c44d61f5d16676abd771c58123f8c2427e3fca873a77224ed"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_fit(held, training, normalization, calibration, query_sessions, source_sessions):
    require(held in UNITS, "invalid unit")
    for group in (training, normalization, calibration):
        require(set(group) <= set(UNITS) - {held}, "machine leakage")
    require(
        query_sessions
        and source_sessions
        and all(query_sessions)
        and all(source_sessions)
        and not set(query_sessions) & set(source_sessions),
        "unverified session separation",
    )


def vectors(paths, values):
    require(len(paths) == len(set(paths)) and len(paths) > 0, "duplicate or absent identities")
    require(values.shape == (len(paths), 768) and np.isfinite(values).all(), "invalid vectors")
    norms = np.linalg.norm(values.astype(float), axis=1)
    require(np.all(norms > 0), "empty embeddings")
    return values / norms[:, None]


def waveform(x, sr, metadata):
    require(sr == 16000 and x.shape == (160000,) and np.all(np.isfinite(x)), "invalid waveform")
    require(np.max(abs(x)) < 1 and np.std(x) > 1e-7, "unusable level")
    require(
        metadata
        and metadata.get("machine") in UNITS
        and metadata.get("label") in ("normal", "abnormal"),
        "invalid metadata",
    )


def check_bank(queries, refs, normal):
    require(
        len(refs) == 5
        and len(set(refs)) == 5
        and not set(queries) & set(refs)
        and set(refs) <= set(normal),
        "invalid enrollment",
    )


def operating(scores, labels, cut, accepted, direction="higher"):
    require(
        direction == "higher" and scores.size and scores.shape == labels.shape == accepted.shape,
        "missing or reversed detector",
    )
    require(
        np.isfinite(cut)
        and np.all(np.isfinite(scores))
        and set(labels) == {0, 1}
        and accepted.dtype == bool,
        "invalid scores, eligibility or labels",
    )
    high = scores >= cut
    return dict(
        fpr=float(np.mean((high | ~accepted)[labels == 0])),
        fnr=float(np.mean((~high | ~accepted)[labels == 1])),
        coverage=float(accepted.mean()),
    )


def summary(scores, labels):
    require(
        scores.ndim == 3
        and scores.shape[0] == 6
        and scores.shape[2] == 208
        and labels.shape == (6, 208)
        and scores.shape[1] > 0
        and np.isfinite(scores).all(),
        "invalid cube",
    )
    units = []
    for i, x in enumerate(scores):
        source = np.concatenate([scores[j][:, labels[j] == 0].ravel() for j in range(6) if j != i])
        allowed = len(source) // 20
        t = float(np.nextafter(float(np.sort(source)[-allowed - 1]), np.inf))
        y = np.broadcast_to(labels[i], x.shape)
        metrics = operating(x.astype(float).ravel(), y.ravel(), t, np.ones(x.size, bool))
        metrics.update(cut=t, auc=float(np.mean([roc_auc_score(labels[i], s) for s in x])))
        units.append(metrics)
    return {k: float(np.mean([m[k] for m in units])) for k in ("fpr", "fnr", "auc")} | {
        "units": dict(zip(UNITS, units, strict=True))
    }


def features(x):
    _, env = welch(np.abs(hilbert(x)), 16000, nperseg=4096)
    _, freq = welch(x, 16000, nperseg=1024)
    return [10 * np.log10(np.maximum(a, 1e-24)) for a in (env[1:257], freq[1:])]


def replay(draws=5):
    split = DATA / "manifests/attempt4-folds.csv"
    cache = DATA / "interim/beats_iter3_plus_as2m.npz"
    require(sha(split) == FROZEN and sha(cache) == BEATS, "lineage mismatch")
    with split.open() as f:
        folds = list(csv.DictReader(f))
    with (DATA / "manifests/mimii.csv").open() as f:
        manifest = {r["path"]: r for r in csv.DictReader(f)}
    with np.load(cache, allow_pickle=False) as z:
        embeddings = dict(zip(z["paths"], vectors(z["paths"], z["emb"]), strict=True))
    seen = set()
    fingerprints = []
    labels = []
    cubes = {k: [] for k in ("M0", "M1", "M12", "nearest", "hybrid")}
    for unit in UNITS:
        fold = [r for r in folds if r["machine_type"] + "/" + r["target"] == unit]
        tests = [r for r in fold if r["role"] == "target_test"]
        query = [r["path"] for r in tests]
        enroll = [r for r in fold if r["role"] == "enroll" and int(r["rank"]) < 15]
        normal = sorted(set(r["path"] for r in enroll))
        paths = query + normal
        y = np.array([int(r["label"] == "abnormal") for r in tests])
        require(len(query) == 208 and y.sum() == 100 and len(set(paths)) == len(paths), "queries")
        labels.append(y)
        for row in tests + enroll:
            meta = manifest[row["path"]]
            require(
                meta["machine_type"] + "/" + meta["machine_id"] == unit
                and meta["label"] == row["label"]
                and (row["role"] != "enroll" or meta["label"] == "normal"),
                "label or identity",
            )
        with np.load(
            ROOT / ".cache/v41" / (unit.replace("/", "_") + ".npz"), allow_pickle=False
        ) as b:
            require(b["paths"].tolist() == paths and np.array_equal(y, b["labels"]), "cache order")
            for d, bank in enumerate(b["banks"]):
                original = [
                    r["path"]
                    for r in sorted(enroll, key=lambda r: int(r["rank"]))
                    if int(r["draw"]) == d
                ]
                require([paths[i] for i in bank] == original, "cache bank")
            banks = (
                b["banks"][:, :5]
                if draws == 5
                else np.stack(
                    [
                        np.random.default_rng(4100 + d).choice(
                            np.unique(b["banks"]), 5, replace=False
                        )
                        for d in range(draws)
                    ]
                )
            )
            raw = []
            for path in paths:
                file = DATA / "raw/mimii" / path
                require(sha(file) == manifest[path]["source_sha256"], "source digest")
                data, sr = sf.read(file, dtype="float32", always_2d=True)
                x = np.ascontiguousarray(data[:, 0])
                require(sr == 16000 and x.size == 160000 and np.isfinite(x).all(), "format")
                digest = hashlib.sha256(x.tobytes()).digest()
                require(digest not in seen, "repeated waveform")
                seen.add(digest)
                fp = np.mean(x.reshape(100, -1).astype(float) ** 2, axis=1)
                fingerprints.append((fp - fp.mean()) / np.linalg.norm(fp - fp.mean()))
                raw.append(features(x))
            env, w = (np.asarray(a, float) for a in zip(*raw, strict=True))
            np.testing.assert_allclose(env, b["10_envelope"], atol=0.0001, rtol=0)
            np.testing.assert_allclose(w, b["10_welch"], atol=0.0001, rtol=0)
        emb = np.array([embeddings[p] for p in paths])
        unit_scores = {k: [] for k in cubes}
        for bank in banks:
            check_bank(query, [paths[j] for j in bank], normal)
            center = np.median(env[bank], axis=0)
            distance = np.mean(abs(env[:208] - center), axis=1)
            spread = np.median(np.mean(abs(env[bank] - center), axis=1))
            closest = np.min([np.mean(abs(w[:208] - w[j]), axis=1) for j in bank], axis=0)
            nearest = 1 - (emb[:208] @ emb[bank].T).max(axis=1)
            unit_scores["M0"].append(distance)
            scale = np.maximum(1.0, 1.4826 * np.median(abs(env[bank] - center), axis=0))
            unit_scores["M1"].append(np.mean(abs(env[:208] - center) / scale, axis=1))
            unit_scores["M12"].append((distance + closest - spread) / 2)
            unit_scores["nearest"].append(nearest)
            unit_scores["hybrid"].append(distance / 10 + 10 * nearest)
        for k in cubes:
            cubes[k].append(unit_scores[k])
    corr = np.asarray(fingerprints) @ np.asarray(fingerprints).T
    require(np.isfinite(corr).all(), "nonfinite fingerprint")
    return (
        np.array(labels),
        {k: np.array(v) for k, v in cubes.items()},
        dict(
            unique_waveforms=len(seen),
            near_duplicate_pairs=int((np.triu(corr, 1) > 0.999).sum()),
            cache_vectors=len(embeddings),
            cache_sha256=BEATS,
            manifest_sha256=FROZEN,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, choices=(5, 30, 100), default=5)
    parser.add_argument("--check", action="append", default=[], help="archive.npz:key:replay_key")
    args = parser.parse_args()
    y, cubes, audit = replay(args.draws)
    for item in args.check:
        path, key, control = item.rsplit(":", 2)
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_allclose(archive[key], cubes[control], rtol=1e-6, atol=1e-6)
    report = dict(
        audit=audit, matched=args.check, results={k: summary(x, y) for k, x in cubes.items()}
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
