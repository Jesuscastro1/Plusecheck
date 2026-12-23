"""Descriptive DUE section 00 only. No tuning or confirmation access."""

import csv
import hashlib
import json
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from tools.research import v4_features as vf
from tools.research import v41_data as due

DOMAINS = ("source", "target")


def section(machine, archive, known):
    names = sorted(n for n in archive.namelist() if "/section_00_" in n and n.endswith(".wav"))
    meta = {n: due.parse(machine, n) for n in names}
    if not names or len(meta) != len(names) or any(m["section"] != "00" for m in meta.values()):
        raise ValueError("invalid section 00 archive entries")
    queries = {
        d: [n for n, v in meta.items() if v["domain"] == d and v["split"] == "test"]
        for d in DOMAINS
    }
    refs = {
        d: [
            n
            for n, v in meta.items()
            if v["domain"] == d and v["split"] == "train" and v["condition"] == "normal"
        ][:5]
        for d in DOMAINS
    }
    requested = sorted({n for group in (*queries.values(), *refs.values()) for n in group})
    decoded = {}
    hashes = set()
    for n in requested:
        raw = archive.read(n)
        pcm = due.decode(raw)
        key = hashlib.sha256(pcm.tobytes()).digest()
        if key in hashes or hashlib.sha256(raw).hexdigest() in known:
            raise ValueError("duplicate audio or known MIMII overlap")
        hashes.add(key)
        decoded[n] = pcm
    vectors = {n: vf.features(x.astype(np.float32) / 32768)["envelope"] for n, x in decoded.items()}
    result = {}
    for track, d in zip(("A", "B"), DOMAINS, strict=True):
        if len(refs[d]) != 5:
            result[track] = dict(blocked="fewer than five healthy training references")
            continue
        prototype = np.median(np.array([vectors[n] for n in refs[d]], float), axis=0)
        metrics = {}
        for test, files in queries.items():
            y = [int(meta[n]["condition"] == "anomaly") for n in files]
            if set(y) != {0, 1}:
                metrics[test] = dict(blocked="need both labels")
                continue
            scores = [np.abs(vectors[n] - prototype).mean() for n in files]
            metrics[test] = dict(
                healthy=len(y) - sum(y),
                anomalous=sum(y),
                auc=float(roc_auc_score(y, scores)),
                average_precision=float(average_precision_score(y, scores)),
                pauc10=float(roc_auc_score(y, scores, max_fpr=0.1)),
            )
        result[track] = dict(enrollment=d, reference_paths=refs[d], metrics=metrics)
    return result


def main():
    start = time.perf_counter()
    results = {}
    with Path("ml/data/manifests/mimii.csv").open() as fp:
        known = {r["source_sha256"] for r in csv.DictReader(fp)}
    for machine in ("fan", "pump"):
        try:
            with zipfile.ZipFile(due.verify(machine)) as z:
                results[machine] = section(machine, z, known)
        except (ValueError, FileNotFoundError, zipfile.BadZipFile) as exc:
            results[machine] = dict(
                blocked=type(exc).__name__ if isinstance(exc, FileNotFoundError) else str(exc)
            )
    data = dict(
        benchmark="C descriptive DUE",
        agent="09",
        hypothesis="M0 differs across domains",
        git_base=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        split="section 00 only, labeled test, training references",
        archives=due.FILES,
        architecture="V4 envelope L1 to median",
        seed="lexical first five, one bank each",
        calibration="none",
        training="none",
        results=results,
        runtime_s=time.perf_counter() - start,
        memory_mb=None,
        reproduction="uv run python -m experiments.v41.domain_due",
        recommendation="No selection or machine-level inference. Session identity unverified.",
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
