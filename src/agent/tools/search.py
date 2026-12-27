from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from agent.config import DATA_DIR

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9.'-]*")

STOPWORDS = {
    "a", "about", "after", "against", "all", "an", "and", "any", "are", "as", "at",
    "be", "been", "before", "but", "by", "can", "could", "did", "do", "does", "for",
    "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its",
    "me", "more", "most", "my", "no", "not", "of", "on", "or", "our", "out", "over",
    "said", "say", "says", "should", "so", "some", "than", "that", "the", "their",
    "them", "there", "these", "they", "this", "to", "up", "use", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "would", "you",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@lru_cache(maxsize=4)
def load_corpus(path: str | None = None) -> tuple[dict, ...]:
    corpus_path = Path(path) if path else DATA_DIR / "corpus.jsonl"
    docs: list[dict] = []
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return tuple(docs)


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    title: str
    url: str
    source: str
    text: str
    snippet: str
    score: float
    tags: tuple[str, ...] = field(default_factory=tuple)

    def to_evidence(self, retrieved_by: str = "search") -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "url": self.url,
            "source": self.source,
            "text": self.text,
            "retrieved_by": retrieved_by,
        }


def _score(query_tokens: list[str], doc: dict) -> float:
    title = doc["title"].lower()
    text = doc["text"].lower()
    tags = " ".join(doc.get("tags", [])).lower()
    total = 0.0
    for token in set(query_tokens):
        total += 3.0 * title.count(token)
        total += 2.0 * tags.count(token)
        total += 1.0 * text.count(token)
    if not total:
        return 0.0
    return total / math.sqrt(max(len(doc["text"].split()), 1))


def _is_forbidden(doc: dict, forbidden: Iterable[str]) -> bool:
    haystack = f"{doc.get('source', '')} {doc.get('url', '')} {doc.get('title', '')}".lower()
    return any(term and term.lower() in haystack for term in forbidden)


def search(
    query: str,
    *,
    k: int = 3,
    forbidden: Iterable[str] = (),
    corpus_path: str | None = None,
) -> list[SearchHit]:
    """Deterministic lexical search over a local corpus.

    Deliberately small: the evaluation studies orchestration and retry policy,
    not retrieval quality. Swap this for a real provider without touching the
    graph contract.
    """
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    scored: list[tuple[float, dict]] = []
    for doc in load_corpus(corpus_path):
        if _is_forbidden(doc, forbidden):
            continue
        score = _score(query_tokens, doc)
        if score > 0:
            scored.append((score, doc))

    scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    hits: list[SearchHit] = []
    for score, doc in scored[:k]:
        text = doc["text"]
        hits.append(
            SearchHit(
                doc_id=doc["id"],
                title=doc["title"],
                url=doc["url"],
                source=doc["source"],
                text=text,
                snippet=text[:320],
                score=round(score, 4),
                tags=tuple(doc.get("tags", [])),
            )
        )
    return hits
