"""Hybrid recall: independent retrieval strategies fused by reciprocal rank."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .records import Candidate, RecordRef

RRF_K = 60


class Embedder(Protocol):
    """Turns text into vectors. `model` names the vector space stored alongside each vector."""

    model: str

    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]: ...


class Reranker(Protocol):
    async def rerank(self, query: str, documents: Sequence[str]) -> list[tuple[int, float]]: ...


@dataclass(frozen=True)
class NeuralEmbedder:
    """Embeds through a Neural Engine connection, for example local Ollama `nomic-embed-text`."""

    engine: Any
    connection: Any
    model: str
    dimensions: int | None = None

    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        from miax.neural.vectors.operations import TextEmbedding

        settings = {'dimensions': self.dimensions} if self.dimensions else {}
        vectors = await self.engine.infer(TextEmbedding(self.connection, self.model, list(texts), settings)).result()
        return [tuple(item.values) for item in sorted(vectors, key=lambda item: item.index)]


@dataclass(frozen=True)
class NeuralReranker:
    engine: Any
    connection: Any
    model: str

    async def rerank(self, query: str, documents: Sequence[str]) -> list[tuple[int, float]]:
        from miax.neural.vectors.operations import Reranking

        ranked = await self.engine.infer(Reranking(self.connection, self.model, query, list(documents))).result()
        return [(item.index, item.score) for item in ranked]


def fuse(rankings: dict[str, Sequence[Candidate]], *, weights: dict[str, float] | None = None,
         k: int = RRF_K) -> list[tuple[RecordRef, float, tuple[str, ...]]]:
    """Reciprocal rank fusion. Scores from different strategies are never compared directly."""
    scores: dict[RecordRef, float] = {}
    sources: dict[RecordRef, list[str]] = {}
    for name, candidates in rankings.items():
        weight = (weights or {}).get(name, 1.0)
        for rank, candidate in enumerate(candidates):
            scores[candidate.ref] = scores.get(candidate.ref, 0.0) + weight / (k + rank + 1)
            sources.setdefault(candidate.ref, []).append(name)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [(ref, score, tuple(sources[ref])) for ref, score in ordered]
