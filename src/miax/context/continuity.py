"""Bounded conversational notes that can outlive recordings and topic changes."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from uuid import uuid4

from ..state.base import StateStore
from ..state.records import ContinuityNote
from .relevance import LexicalRelevance, RelevanceScorer, terms


def fingerprint(content: str) -> str:
    return sha256(' '.join(content.casefold().split()).encode()).hexdigest()


def excerpt(content: str, limit: int) -> str:
    compact = ' '.join(content.split())
    return compact if len(compact) <= limit else compact[:limit - 1].rsplit(' ', 1)[0] + '…'


@dataclass(frozen=True)
class ContinuityPolicy:
    max_notes: int = 128
    max_age_seconds: float = 30 * 86400
    note_characters: int = 320
    recall_limit: int = 4
    minimum_score: float = .12
    followup_seconds: float = 300

    def __post_init__(self):
        if self.max_notes < 1 or self.max_age_seconds <= 0 or self.note_characters < 32 or self.recall_limit < 1 or not 0 <= self.minimum_score <= 1 or self.followup_seconds < 0:
            raise ValueError('Invalid continuity policy.')


class ContextManager:
    def __init__(self, store: StateStore, *, policy: ContinuityPolicy | None = None,
                 scorer: RelevanceScorer | None = None,
                 summarize: Callable[[str, str, int], tuple[str, str]] | None = None):
        self.store = store
        self.policy = policy or ContinuityPolicy()
        self.scorer = scorer or LexicalRelevance()
        # The default retains bounded excerpts, not a complete transcript or a
        # semantic summary. Applications may supply a summarizer explicitly.
        self.summarize = summarize or (lambda content, reply, limit: (excerpt(content, limit), excerpt(reply, limit)))

    def note(self, assistant_id: str, content: str, reply: str, source: str | None, *, related: tuple[ContinuityNote, ...] = (), dependencies: tuple[tuple[str, str], ...] = ()) -> ContinuityNote | None:
        anchors = terms(content) | frozenset(term for note in related for term in note.terms)
        if not anchors:
            return None
        focus_input = content + (" Prior focus: " + related[0].focus if related else "")
        focus, outcome = self.summarize(focus_input, reply, self.policy.note_characters)
        if not isinstance(focus, str) or not isinstance(outcome, str):
            raise ValueError('A continuity summarizer must return text.')
        return ContinuityNote(uuid4().hex, assistant_id, excerpt(focus, self.policy.note_characters),
                              excerpt(outcome, self.policy.note_characters), tuple(sorted(anchors)[:64]),
                              fingerprint(content), source, self.store.clock(), dependencies)

    def recall(self, assistant_id: str, query: str, *, exclude: frozenset[str] = frozenset(), allow_recent: bool = False) -> list[tuple[float, ContinuityNote]]:
        oldest = self.store.clock() - self.policy.max_age_seconds
        ranked = []
        notes = self.store.contexts(assistant_id)
        if allow_recent and not terms(query):
            recent = [note for note in notes if note.input_hash not in exclude
                      and note.updated_at >= max(oldest, self.store.clock() - self.policy.followup_seconds)]
            return [(1.0, recent[0])] if recent else []
        for note in notes:
            if note.updated_at < oldest or note.input_hash in exclude:
                continue
            score = self.scorer.score(query, note.focus + ' ' + ' '.join(note.terms))
            if score > 0 and score >= self.policy.minimum_score:
                ranked.append((score, note))
        ranked.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
        return ranked[:self.policy.recall_limit]

    def forget(self, assistant_id: str, identifier: str) -> bool:
        return self.store.forget_context(assistant_id, identifier)
