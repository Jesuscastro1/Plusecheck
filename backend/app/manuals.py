"""Offline, reviewer-controlled adapter for title-prefixed manual passages."""

import json
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

SOURCES = ("manual", "bulletin", "troubleshooting", "related", "technical", "community")
SAFETY = (
    "Audio cannot diagnose a fault. Keep clear of moving equipment. "
    "Leave inspection of electrical, high-voltage, gas, rotating or pressurized "
    "equipment to qualified personnel."
)


def key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def model_key(value: str) -> str:
    return re.sub(r"[- ]", "", key(value))


@dataclass(frozen=True)
class Passage:
    manufacturer: str
    model: str
    category: str
    title: str
    version: str
    published: str
    url: str
    page: int
    section: str
    retrieved: str
    source: str
    compatibility: str
    symptom: str
    quotation: str
    reviewed: bool

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if name not in {"page", "reviewed"} and (not isinstance(value, str) or not key(value)):
                raise ValueError("Missing passage metadata")
        parsed = urlsplit(self.url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or self.reviewed is not True
            or type(self.page) is not int
            or self.page < 1
            or self.source not in SOURCES
            or not model_key(self.model)
            or date.fromisoformat(self.retrieved) < date.fromisoformat(self.published)
            or key(self.symptom) not in key(self.quotation)
        ):
            raise ValueError("Invalid or unreviewed passage")


def load_catalog(path: Path) -> tuple[Passage, ...]:
    """Only load local administrator-reviewed JSON, never customer uploads."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Expected an array of reviewed passages")
    return tuple(dict.fromkeys(Passage(**row) for row in rows))


# Optional local adapter returns indices into the supplied title-prefixed chunks.
Semantic = Callable[[str, Sequence[str]], Sequence[int]]


def explain(
    manufacturer: str,
    model: str,
    category: str,
    observation: str,
    passages: Sequence[Passage] = (),
    *,
    semantic: Semantic | None = None,
) -> dict[str, object]:
    """Return quoted evidence for one positive, human-confirmed symptom label."""
    identity = (key(manufacturer), model_key(model), key(category))
    eligible = [
        p
        for p in passages
        if (key(p.manufacturer), model_key(p.model), key(p.category)) == identity
        and p.compatibility == "exact"
        and p.source in SOURCES[:3]
        and re.search(r"[a-z]", key(p.symptom))
        and not re.search(r"\d|\bhz\b", key(p.symptom))
    ]
    ranks: dict[int, int] = {}
    if semantic and eligible:
        chunks = [f"{p.title}\n{p.quotation}" for p in eligible]
        ranks = {i: rank for rank, i in enumerate(semantic(observation, chunks))}
    ordered = sorted(
        enumerate(eligible),
        key=lambda item: (SOURCES.index(item[1].source), ranks.get(item[0], len(ranks))),
    )
    hits = [p for _, p in ordered if key(p.symptom) == key(observation)][:5]
    return {
        "observation": observation,
        "abstained": not hits,
        "documented_possibilities": [
            {"quote": p.quotation, "citation": i} for i, p in enumerate(hits, 1)
        ],
        "citations": [asdict(p) for p in hits],
        "unsupported": "No component failure can be established from sound alone.",
        "missing": [] if hits else ["Reviewed exact-model evidence for this symptom"],
        "next_steps": SAFETY,
    }
