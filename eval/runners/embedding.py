"""Embedding-similarity runner. Embedder is injected (Protocol) — no model bundled here.

Default embedder will be a local sentence-transformers `bge-small-en-v1.5` wired
during W3 day 2; OpenAI text-embedding-3-small available as fallback. See
docs/notes/03-eval-harness-design.md §Open questions.
"""

from __future__ import annotations

import math
from typing import Protocol

from ..types import EvalCase, RunnerScore


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"embedding length mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class EmbeddingSimilarity:
    name = "embedding_similarity"

    def __init__(self, embedder: Embedder, threshold: float = 0.85) -> None:
        self.embedder = embedder
        self.threshold = threshold

    def score(self, case: EvalCase, response: str) -> RunnerScore:
        target = (case.expected or {}).get("embedding_target")
        if target is None:
            return RunnerScore(
                runner_name=self.name,
                score=math.nan,
                detail={"reason": "no embedding_target"},
            )
        sim = cosine(self.embedder.embed(response), self.embedder.embed(str(target)))
        return RunnerScore(
            runner_name=self.name,
            score=1.0 if sim >= self.threshold else 0.0,
            detail={"similarity": sim, "threshold": self.threshold},
        )
