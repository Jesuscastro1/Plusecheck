"""Optional offline MPNet and cosine Chroma adapter for reviewed, model-filtered text."""

import hashlib
import importlib
import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any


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
