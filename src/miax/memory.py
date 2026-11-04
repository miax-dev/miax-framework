"""Explicit long-term memories, independent of transcripts and continuity notes."""

from .context.relevance import LexicalRelevance, RelevanceScorer
from .state.base import StateStore
from .state.records import MemoryEntry


class MemoryManager:
    def __init__(self, store: StateStore, *, scorer: RelevanceScorer | None = None, capacity: int = 1024):
        if capacity < 1:
            raise ValueError('Memory capacity must be positive.')
        self.store, self.capacity = store, capacity
        self.scorer = scorer or LexicalRelevance()

    def remember(self, assistant_id: str, key: str, content: str) -> MemoryEntry:
        return self.store.remember(assistant_id, key, content, limit=self.capacity)

    def recall(self, assistant_id: str, query: str, *, limit: int = 4) -> list[tuple[float, MemoryEntry]]:
        ranked = [(self.scorer.score(query, item.key + ' ' + item.content), item) for item in self.store.memories(assistant_id)]
        ranked.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
        return [item for item in ranked if item[0] > 0][:limit]

    def forget(self, assistant_id: str, identifier: str) -> bool:
        return self.store.forget_memory(assistant_id, identifier)
