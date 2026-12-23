"""Offline V41-E033 evaluation of manually curated manufacturer evidence."""

import json
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

from app.manuals import Passage, explain

BASE = "https://www.grundfos.com/content/dam/local/en-us/activity-assets/domestic-cold-water/downloads/"
URLS = [
    BASE + "Grundfosliterature-6512334-ALPHA%2015-55%20HWR-T-IO.pdf",
    BASE + "Grundfosliterature-6128280-ALPHA-15-55-HWR-D-IO.pdf",
    BASE + "99475108_1220_ALPHA%2026-99_IO.pdf",
    "https://api.grundfos.com/literature/Grundfosliterature-5235366.pdf",
    "https://api.grundfos.com/literature/Grundfosliterature-5261414.pdf",
    "https://api.grundfos.com/literature/Grundfosliterature-6890134.pdf",
    "https://api.grundfos.com/literature/Grundfosliterature-6821080.pdf",
    "https://api.grundfos.com/literature/Grundfosliterature-6013343.pdf",
    "https://api.grundfos.com/literature/Grundfosliterature-4362862.pdf",
    "https://api.grundfos.com/literature/Grundfosliterature-5992814.pdf",
]
MODELS = [
    "ALPHA 15-55 HWR-T",
    "ALPHA 15-55 HWR-D",
    "ALPHA2 26-99",
    "ALPHA2",
    "ALPHA1",
    "UPM4",
    "UPM3",
    "ALPHA2",
    "UP Series 200",
    "ALPHA1 L",
]
PAGES = [12, 19, 8, 19, 15, 17, 20, 16, 8, 10]
TIMESTAMP = "2026-12-22T13:59:45-06:00"


def sources():
    for i, model in enumerate(MODELS):
        exact = i < 3
        symptom = "startup noise" if i in (2, 9) else "pump noise"
        note = (
            "Startup noise may accompany trapped air."
            if i in (2, 9)
            else (
                "Pump noise can occur with trapped air or missing liquid."
                if i < 2
                else "Pump noise may accompany trapped air."
            )
        )
        p = Passage(
            "Grundfos",
            model,
            "pump",
            model + " installation and operating instructions",
            "unknown",
            "unknown",
            URLS[i],
            PAGES[i],
            "Startup" if i in (2, 9) else "Fault finding",
            "2026-12-22",
            "manual",
            "exact" if exact else "family",
            symptom,
            note,
            True,
        )
        yield p


def main():
    start = time.perf_counter()
    catalog = list(sources())
    cases = [
        (MODELS[0], "pump noise", 0),
        (MODELS[1], "pump noise", 1),
        (MODELS[2], "startup noise", 2),
        ("ALPHA 15-55 HWR", "pump noise", None),
        ("ALPHA 15-55 HWR-X", "pump noise", None),
        ("ALPHA2", "pump noise", None),
        ("ALPHA1 L", "startup noise", None),
    ]
    cases.extend(
        (MODELS[0], s, None)
        for s in [
            "clicking",
            "rattling",
            "humming",
            "squealing",
            "grinding",
            "vibration",
            "intermittent sounds",
            "normal operating sounds",
            "300 Hz",
        ]
    )
    rows = []
    timings = []
    for model, symptom, target in cases:
        for _ in range(100):
            t = time.perf_counter_ns()
            result = explain("Grundfos", model, "pump", symptom, catalog)
            timings.append((time.perf_counter_ns() - t) / 1e6)
        ids = [URLS.index(c["url"]) for c in result["citations"]]
        claims = result["documented_possibilities"]
        covered = sum(
            1
            for c in claims
            if 1 <= c["citation"] <= len(ids)
            and ids[c["citation"] - 1] == target
            and c["quote"] == catalog[target].quotation
        )
        rows.append(
            dict(
                model=model,
                symptom=symptom,
                target=target,
                hits=ids,
                claims=len(claims),
                covered=covered,
                abstained=result["abstained"],
            )
        )
    supported = [r for r in rows if r["target"] is not None]
    unsupported = [r for r in rows if r["target"] is None]
    hits = sum(len(r["hits"]) for r in rows)
    claims = sum(r["claims"] for r in rows)
    covered = sum(r["covered"] for r in rows)
    metrics = dict(
        recall_at_5=mean(r["target"] in r["hits"] for r in supported),
        precision_at_5=mean(int(r["target"] in r["hits"]) / 5 for r in supported),
        mrr=mean(
            1 / (1 + r["hits"].index(r["target"])) if r["target"] in r["hits"] else 0
            for r in supported
        ),
        citation_correctness=sum(i == r["target"] for r in rows for i in r["hits"]) / max(1, hits),
        citation_coverage=covered / max(1, claims),
        exact_model=sum(i < 3 and MODELS[i] == r["model"] for r in rows for i in r["hits"])
        / max(1, hits),
        unsupported_claim_rate=(claims - covered) / max(1, claims),
        appropriate_abstention=mean(r["abstained"] for r in unsupported),
        latency_median_ms=median(timings),
        generation_cost_usd=0,
    )
    documents = []
    for i, p in enumerate(catalog):
        d = asdict(p)
        d["summary"] = d.pop("quotation")
        d["family"] = MODELS[i].split()[0]
        if i >= 3:
            d["model"] = None
        d["retrieval_timestamp"] = TIMESTAMP
        documents.append(d)
    record = dict(
        experiment_id="V41-E033",
        agent=11,
        hypothesis="Metadata blocks incompatible sources",
        baseline="V4 synthetic only, separate corpus",
        configuration="BM25 plus exact identity",
        git_commit="12878d1",
        dataset_version="Grundfos indexed public excerpts 2026-12-22",
        split="curated development controls",
        enrollment="none",
        seed="deterministic",
        training="none",
        scoring="macro supported queries; fixed five slots",
        threshold="exact label",
        metrics=metrics,
        runtime_s=time.perf_counter() - start,
        memory_mb=None,
        failures="Limited exact coverage. Family evidence withheld. No independent human audit.",
        recommendation="Manually verify editions and expand model coverage before deployment.",
        reproduction="uv run python -m tools.research.v41_manuals",
        artifacts=["experiments/v41/manuals.json", "docs/v41/manuals.md"],
        documents=documents,
        results=rows,
    )
    assert hits == covered == 3 and all(r["abstained"] for r in unsupported)
    path = Path(record["artifacts"][0])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    print(metrics)


if __name__ == "__main__":
    main()
