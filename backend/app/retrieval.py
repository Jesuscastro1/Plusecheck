"""Local BM25 and optional reciprocal-rank fusion for approved passages."""

import hashlib
import importlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


def tokens(text: str) -> Counter[str]:
    return Counter(re.findall(r"\w+", text.casefold()))


def rank(
    query: str,
    chunks: Sequence[str],
    semantic: Callable[[str, Sequence[str]], Sequence[int]] | None = None,
) -> dict[int, int]:
    if not chunks:
        return {}
    docs = [tokens(c) for c in chunks]
    n = len(docs)
    avg = sum(d.total() for d in docs) / n or 1
    weights = {t: math.log((n + 1) / (sum(t in d for d in docs) + 0.5)) for t in tokens(query)}
    scores = [
        sum(
            w * d[t] * 2.2 / (d[t] + 1.2 * (0.25 + 0.75 * d.total() / avg))
            for t, w in weights.items()
        )
        for d in docs
    ]
    ordered = sorted(range(n), key=lambda i: -scores[i])
    fused = {i: 1 / (61 + r) for r, i in enumerate(ordered)}
    if semantic:
        for r, i in enumerate(dict.fromkeys(semantic(query, chunks))):
            if i in fused:
                fused[i] += 1 / (61 + r)
    return {i: r for r, i in enumerate(sorted(ordered, key=lambda i: -fused[i]))}


@dataclass(frozen=True)
class Observations:
    operating_state: str
    baseline_verified: bool
    recording_quality: str
    events: tuple[str, ...]
    frequency_hz: tuple[float, float] | None
    repetition_s: float | None
    recurrence: int
    change_db: float | None
    uncertainty: str


def report(
    machine: dict[str, str], observations: Observations, symptom: str, catalog: Sequence[Any]
) -> dict[str, Any]:
    from .manuals import explain

    result = explain(
        machine["manufacturer"],
        machine["model"],
        machine["category"],
        symptom if observations.recording_quality == "acceptable" else "",
        catalog,
    )
    return dict(
        machine=machine,
        observations=asdict(observations),
        reported_symptom=symptom,
        evidence=result,
        customer_actions=[],
        inspection=result["next_steps"],
    )


class LocalIndex:
    def __init__(self, encoder: Any, store: Any, revision: str):
        self.encoder = encoder
        self.store = store
        self.revision = revision

    def vectors(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = self.encoder.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        ).tolist()
        if len(vectors) != len(texts) or any(len(v) != 768 for v in vectors):
            raise ValueError("Expected normalized MPNet vectors of dimension 768")
        return vectors

    def __call__(self, query: str, chunks: Sequence[str]) -> list[int]:
        if not chunks or not query.strip():
            return []
        payload = json.dumps([self.revision, list(chunks)], ensure_ascii=False).encode()
        name = "pulsecheck-" + hashlib.sha256(payload).hexdigest()[:40]
        index = self.store.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        if index.count() != len(chunks):
            index.upsert(ids=[str(i) for i in range(len(chunks))], embeddings=self.vectors(chunks))
        matches = index.query(query_embeddings=self.vectors([query]), n_results=min(5, len(chunks)))
        return [int(i) for i in matches["ids"][0] if 0 <= int(i) < len(chunks)]


@lru_cache(maxsize=1)
def offline_index(directory: str) -> LocalIndex:
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected installed MPNet directory")
    encoder = importlib.import_module("sentence_transformers").SentenceTransformer(
        str(root), device="cpu", local_files_only=True, trust_remote_code=False
    )
    store = importlib.import_module("chromadb").EphemeralClient(
        settings=importlib.import_module("chromadb.config").Settings(anonymized_telemetry=False)
    )
    return LocalIndex(encoder, store, str(root))
