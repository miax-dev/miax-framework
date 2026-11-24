"""Context and memory records.

Context is ordered, append-only working history. Memory is durable knowledge
promoted from it. Topics are overlapping relevance labels, never access walls.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

type RecordKind = Literal['entry', 'memory', 'topic', 'context']
type AttachmentMode = Literal['writer', 'reader']
type MemoryStatus = Literal['active', 'superseded', 'forgotten']

RECORD_KINDS = frozenset({'entry', 'memory', 'topic', 'context'})
ENTRY_ROLES = frozenset({'user', 'assistant', 'tool', 'system', 'event', 'summary'})


class ContextError(Exception):
    """A refused context or memory operation, identified by a stable code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def new_id() -> str:
    return str(uuid4())


def now() -> datetime:
    return datetime.now(UTC)


def estimate_tokens(text: str) -> int:
    return len(text) // 4 + 1


@dataclass(frozen=True)
class RecordRef:
    kind: RecordKind
    id: str

    def __post_init__(self):
        if self.kind not in RECORD_KINDS or not self.id:
            raise ContextError('invalid_reference', f'Unknown record reference {self.kind}:{self.id}.')


@dataclass(frozen=True)
class Context:
    """A centrally owned history: continuous, project, task or any caller-defined kind."""

    id: str
    kind: str
    title: str
    description: str = ''
    parent_id: str | None = None
    status: Literal['active', 'archived'] = 'active'
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # Structured live state, for example positions in a continuous trading task.
    state: Mapping[str, Any] = field(default_factory=dict)
    device: str | None = None
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)


@dataclass(frozen=True)
class Entry:
    """One provider-neutral item in a context. Entries are never rewritten."""

    id: str
    context_id: str
    seq: int
    role: str
    content: str
    author: str | None = None
    # Tool calls, tool call ids, summary coverage and other structured detail.
    data: Mapping[str, Any] = field(default_factory=dict)
    device: str | None = None
    created_at: datetime = field(default_factory=now)


@dataclass(frozen=True)
class NewEntry:
    role: str
    content: str
    author: str | None = None
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.role not in ENTRY_ROLES:
            raise ContextError('invalid_entry', f'Unknown entry role {self.role!r}.')
        if not isinstance(self.content, str):
            raise ContextError('invalid_entry', 'Entry content must be text.')


@dataclass(frozen=True)
class Topic:
    id: str
    title: str
    description: str = ''
    origin: str = 'agent'
    device: str | None = None
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)


@dataclass(frozen=True)
class Memory:
    """Durable knowledge. Corrections supersede; nothing is silently rewritten."""

    id: str
    content: str
    kind: str = 'fact'
    status: MemoryStatus = 'active'
    confidence: float = 1.0
    supersedes: str | None = None
    sources: tuple[RecordRef, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    device: str | None = None
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)

    def changed(self, **changes) -> 'Memory':
        return replace(self, updated_at=now(), **changes)


@dataclass(frozen=True)
class Entity:
    id: str
    name: str
    kind: str = 'thing'
    aliases: tuple[str, ...] = ()
    created_at: datetime = field(default_factory=now)


@dataclass(frozen=True)
class Relation:
    source_id: str
    relation: str
    target_id: str


@dataclass(frozen=True)
class Attachment:
    """An agent's use of a context. A context has at most one writer."""

    context_id: str
    agent_id: str
    mode: AttachmentMode = 'writer'
    attached_at: datetime = field(default_factory=now)


@dataclass(frozen=True)
class Candidate:
    """One record returned by a single retrieval strategy, best first."""

    ref: RecordRef
    score: float


@dataclass(frozen=True)
class RecallHit:
    ref: RecordRef
    content: str
    score: float
    strategies: tuple[str, ...]
    context_id: str | None = None
    created_at: datetime | None = None
    title: str | None = None


@dataclass(frozen=True)
class RecallResult:
    hits: tuple[RecallHit, ...]
    # Strategy name -> candidate count, or an error code when the strategy failed.
    strategies: Mapping[str, int | str] = field(default_factory=dict)


def refs(kind: RecordKind, ids: Sequence[str]) -> tuple[RecordRef, ...]:
    return tuple(RecordRef(kind, item) for item in ids)
