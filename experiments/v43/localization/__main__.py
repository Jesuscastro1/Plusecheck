"""Run with python -m experiments.v43.localization from the checkout root."""

import hashlib
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from pulsecheck_dsp import personal
from pulsecheck_dsp.localization import events
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from experiments.v41.localization_audit import fusion

from . import FIELDS, SEEDS, challenge, match, pools, summarize

OUT = Path(__file__).parent


def auc(a, b):
    if not a or not b:
        return None
    return round(
        float((rankdata(a + b)[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))), 5
    )


def benchmark(split):
    start = time.perf_counter()
    records = defaultdict(list)
    pool = []
    digest = hashlib.sha256()
    for i, (refs, x, meta) in enumerate(challenge(split)):
        if i == 0:
            data = np.concatenate([personal._db(clip) for clip in refs], axis=1)
            center = np.median(data, axis=1, keepdims=True)
            mad = np.median(abs(data - center), axis=1, keepdims=True)
            ref = float(np.mean(refs**2))
            digest.update(refs.tobytes())
        digest.update(x.tobytes())
        digest.update(json.dumps(meta).encode())
        delta = personal._db(x) - center
        z = abs(delta) / np.maximum(1.4826 * mad, 2.0)
        preds = {"v40_v42": personal._events(z, delta), "v43": events(z, delta)}
        if split == "development":
            preds.update(
                four=events(z, delta, diagonal=False),
                no_bridge=events(z, delta, bridge=False),
                no_hysteresis=events(z, delta, weak=6.0),
                adaptive=events(z, delta, adaptive=True),
            )
            pool.append(dict(meta, scores=pools(z, delta, preds["v43"])))
        boxes = {name: [tuple(e[k] for k in FIELDS) for e in hits] for name, hits in preds.items()}
        boxes["v41_fusion"] = fusion(x, ref)
        for name, regions in boxes.items():
            records[name].append(
                dict(meta, predicted=len(regions), matches=match(regions, meta["truth"]))
            )
    results = {}
    for name, rows in records.items():
        results[name] = {"overall": summarize(rows)}
        for key in ("category", "strength", "duration"):
            values = sorted({r[key] for r in rows})
            results[name][key] = {
                v: summarize([r for r in rows if r[key] == v and (key == "category" or r["truth"])])
                for v in values
            }
    screening = {}
    if pool:
        for metric in pool[0]["scores"]:
            negatives = [r["scores"][metric] for r in pool if not r["truth"]]
            screening[metric] = {
                size: auc(
                    [r["scores"][metric] for r in pool if r["truth"] and r["duration"] == size],
                    negatives,
                )
                for size in ("short", "long")
            }
    return dict(
        experiment_id=f"v43-localization-{split}",
        seed=SEEDS[split],
        input_sha256=digest.hexdigest(),
        seconds=time.perf_counter() - start,
        base_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                OUT / "__init__.py",
                Path("packages/pulsecheck-dsp/src/pulsecheck_dsp/localization.py"),
            )
        },
        command="python -m experiments.v43.localization",
        metrics=results,
        aggregate_development_auc=screening,
    )


if __name__ == "__main__":
    for split in SEEDS:
        with threadpool_limits(limits=1):
            report = benchmark(split)
        temporary = OUT / f"{split}.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
        temporary.replace(OUT / f"{split}.json")
        for key, metrics in report["metrics"].items():
            print(split, key, metrics["overall"])
