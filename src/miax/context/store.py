"""Replaceable storage contract for the context service, plus an in-memory store."""

import asyncio
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
import math
import re
from typing import Protocol, runtime_checkable

from .records import (
    Attachment, Candidate, Context, ContextError, Entity, Entry, Memory, NewEntry, RecordKind, RecordRef, Relation,
    Topic, new_id, now,
)

EMBEDDED_ROLES = frozenset({'user', 'assistant', 'summary'})


@runtime_checkable
class ContextStore(Protocol):
    """Persistence used by `ContextService`. Implementations must make `append` atomic per context."""

    async def open(self) -> None: ...
    async def close(self) -> None: ...

    async def put_context(self, context: Context) -> Context: ...
    async def get_context(self, context_id: str) -> Context | None: ...
    async def list_contexts(self, *, kind: str | None = None, parent_id: str | None = None,
                            status: str | None = None) -> tuple[Context, ...]: ...

    async def append(self, context_id: str, entries: Sequence[NewEntry], *, device: str | None) -> tuple[Entry, ...]: ...
    async def entries(self, context_id: str, *, after: int = 0, before: int | None = None,
                      limit: int | None = None, newest: bool = False) -> tuple[Entry, ...]: ...
    async def get_entries(self, ids: Sequence[str]) -> tuple[Entry, ...]: ...

    async def put_attachment(self, attachment: Attachment) -> None: ...
    async def remove_attachment(self, context_id: str, agent_id: str) -> None: ...
    async def attachments(self, context_id: str) -> tuple[Attachment, ...]: ...

    async def put_topic(self, topic: Topic) -> Topic: ...
    async def get_topics(self, ids: Sequence[str]) -> tuple[Topic, ...]: ...
    async def list_topics(self) -> tuple[Topic, ...]: ...
    async def link_topic(self, topic_id: str, ref: RecordRef) -> None: ...
    async def topic_members(self, topic_id: str) -> tuple[RecordRef, ...]: ...
    async def topics_of(self, ref: RecordRef) -> tuple[str, ...]: ...

    async def put_memory(self, memory: Memory) -> Memory: ...
    async def get_memories(self, ids: Sequence[str]) -> tuple[Memory, ...]: ...
    async def list_memories(self, *, status: str | None = 'active', limit: int | None = None) -> tuple[Memory, ...]: ...

    async def put_entity(self, entity: Entity) -> Entity: ...
    async def find_entities(self, names: Sequence[str]) -> tuple[Entity, ...]: ...
    async def link_entity(self, entity_id: str, ref: RecordRef) -> None: ...
    async def entity_members(self, entity_ids: Sequence[str]) -> tuple[RecordRef, ...]: ...
    async def relate(self, relation: Relation) -> None: ...
    async def relations(self, record_id: str) -> tuple[Relation, ...]: ...

    async def set_embedding(self, ref: RecordRef, model: str, vector: Sequence[float]) -> None: ...
    async def missing_embeddings(self, model: str, *, limit: int) -> tuple[tuple[RecordRef, str], ...]: ...

    async def keyword_search(self, query: str, kinds: Sequence[RecordKind], *, limit: int,
                             context_ids: Sequence[str] | None = None) -> tuple[Candidate, ...]: ...
    async def vector_search(self, vector: Sequence[float], model: str, kinds: Sequence[RecordKind], *, limit: int,
                            context_ids: Sequence[str] | None = None) -> tuple[Candidate, ...]: ...
    async def recent(self, kinds: Sequence[RecordKind], *, limit: int,
                     context_ids: Sequence[str] | None = None) -> tuple[Candidate, ...]: ...

    async def get_cursor(self, name: str) -> int: ...
    async def set_cursor(self, name: str, value: int) -> None: ...


_WORD = re.compile(r'\w+', re.UNICODE)


def words(text: str) -> set[str]:
    return {word for word in _WORD.findall(text.lower()) if len(word) > 1}


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


class InMemoryStore:
    """Process-local store for tests, development and degraded operation. Not durable."""

    def __init__(self):
        self.contexts: dict[str, Context] = {}
        self._entries: dict[str, list[Entry]] = defaultdict(list)
        self._entry_index: dict[str, Entry] = {}
        self._attachments: dict[str, dict[str, Attachment]] = defaultdict(dict)
        self.topics: dict[str, Topic] = {}
        self._topic_links: dict[str, list[RecordRef]] = defaultdict(list)
        self.memories: dict[str, Memory] = {}
        self.entities: dict[str, Entity] = {}
        self._entity_links: dict[str, list[RecordRef]] = defaultdict(list)
        self._relations: list[Relation] = []
        self._embeddings: dict[tuple[RecordRef, str], tuple[float, ...]] = {}
        self._cursors: dict[str, int] = {}
        self._lock = asyncio.Lock()

    async def open(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def put_context(self, context: Context) -> Context:
        self.contexts[context.id] = context
        return context

    async def get_context(self, context_id: str) -> Context | None:
        return self.contexts.get(context_id)

    async def list_contexts(self, *, kind=None, parent_id=None, status=None) -> tuple[Context, ...]:
        return tuple(item for item in self.contexts.values()
                     if (kind is None or item.kind == kind) and (parent_id is None or item.parent_id == parent_id)
                     and (status is None or item.status == status))

    async def append(self, context_id: str, entries: Sequence[NewEntry], *, device: str | None) -> tuple[Entry, ...]:
        if context_id not in self.contexts:
            raise ContextError('unknown_context', f'Unknown context {context_id}.')
        async with self._lock:
            history = self._entries[context_id]
            start = history[-1].seq if history else 0
            created = tuple(Entry(new_id(), context_id, start + offset, item.role, item.content, item.author,
                                  dict(item.data), device) for offset, item in enumerate(entries, 1))
            history.extend(created)
            self._entry_index.update((item.id, item) for item in created)
            return created

    async def entries(self, context_id: str, *, after: int = 0, before: int | None = None,
                      limit: int | None = None, newest: bool = False) -> tuple[Entry, ...]:
        selected = [item for item in self._entries.get(context_id, ())
                    if item.seq > after and (before is None or item.seq < before)]
        if limit is not None:
            selected = selected[-limit:] if newest else selected[:limit]
        return tuple(selected)

    async def get_entries(self, ids: Sequence[str]) -> tuple[Entry, ...]:
        return tuple(self._entry_index[item] for item in ids if item in self._entry_index)

    async def put_attachment(self, attachment: Attachment) -> None:
        self._attachments[attachment.context_id][attachment.agent_id] = attachment

    async def remove_attachment(self, context_id: str, agent_id: str) -> None:
        self._attachments[context_id].pop(agent_id, None)

    async def attachments(self, context_id: str) -> tuple[Attachment, ...]:
        return tuple(self._attachments.get(context_id, {}).values())

    async def put_topic(self, topic: Topic) -> Topic:
        self.topics[topic.id] = topic
        return topic

    async def get_topics(self, ids: Sequence[str]) -> tuple[Topic, ...]:
        return tuple(self.topics[item] for item in ids if item in self.topics)

    async def list_topics(self) -> tuple[Topic, ...]:
        return tuple(sorted(self.topics.values(), key=lambda item: item.updated_at, reverse=True))

    async def link_topic(self, topic_id: str, ref: RecordRef) -> None:
        if ref not in self._topic_links[topic_id]:
            self._topic_links[topic_id].append(ref)
            if topic_id in self.topics:
                self.topics[topic_id] = replace(self.topics[topic_id], updated_at=now())

    async def topic_members(self, topic_id: str) -> tuple[RecordRef, ...]:
        return tuple(self._topic_links.get(topic_id, ()))

    async def topics_of(self, ref: RecordRef) -> tuple[str, ...]:
        return tuple(topic for topic, members in self._topic_links.items() if ref in members)

    async def put_memory(self, memory: Memory) -> Memory:
        self.memories[memory.id] = memory
        return memory

    async def get_memories(self, ids: Sequence[str]) -> tuple[Memory, ...]:
        return tuple(self.memories[item] for item in ids if item in self.memories)

    async def list_memories(self, *, status='active', limit=None) -> tuple[Memory, ...]:
        selected = sorted((item for item in self.memories.values() if status is None or item.status == status),
                          key=lambda item: item.updated_at, reverse=True)
        return tuple(selected[:limit] if limit is not None else selected)

    async def put_entity(self, entity: Entity) -> Entity:
        self.entities[entity.id] = entity
        return entity

    async def find_entities(self, names: Sequence[str]) -> tuple[Entity, ...]:
        wanted = {name.casefold() for name in names}
        return tuple(item for item in self.entities.values()
                     if item.name.casefold() in wanted or wanted & {alias.casefold() for alias in item.aliases})

    async def link_entity(self, entity_id: str, ref: RecordRef) -> None:
        if ref not in self._entity_links[entity_id]:
            self._entity_links[entity_id].append(ref)

    async def entity_members(self, entity_ids: Sequence[str]) -> tuple[RecordRef, ...]:
        return tuple(dict.fromkeys(ref for item in entity_ids for ref in self._entity_links.get(item, ())))

    async def relate(self, relation: Relation) -> None:
        if relation not in self._relations:
            self._relations.append(relation)

    async def relations(self, record_id: str) -> tuple[Relation, ...]:
        return tuple(item for item in self._relations if record_id in (item.source_id, item.target_id))

    async def set_embedding(self, ref: RecordRef, model: str, vector: Sequence[float]) -> None:
        self._embeddings[(ref, model)] = tuple(vector)

    def _texts(self, context_ids: Sequence[str] | None = None, kinds: Sequence[RecordKind] = ('entry', 'memory', 'topic')):
        scope = set(context_ids) if context_ids is not None else None
        if 'entry' in kinds:
            for history in self._entries.values():
                for item in history:
                    if scope is None or item.context_id in scope:
                        yield RecordRef('entry', item.id), item.content, item.created_at, item.role
        if 'memory' in kinds:
            for item in self.memories.values():
                if item.status == 'active':
                    yield RecordRef('memory', item.id), item.content, item.updated_at, None
        if 'topic' in kinds:
            for item in self.topics.values():
                yield RecordRef('topic', item.id), f'{item.title}\n{item.description}', item.updated_at, None

    async def missing_embeddings(self, model: str, *, limit: int) -> tuple[tuple[RecordRef, str], ...]:
        missing = [(ref, text) for ref, text, _, role in self._texts()
                   if (role is None or role in EMBEDDED_ROLES) and text.strip() and (ref, model) not in self._embeddings]
        return tuple(missing[:limit])

    async def keyword_search(self, query, kinds, *, limit, context_ids=None) -> tuple[Candidate, ...]:
        wanted = words(query)
        if not wanted:
            return ()
        scored = []
        for ref, text, _, _ in self._texts(context_ids, kinds):
            overlap = len(wanted & words(text))
            if overlap:
                scored.append(Candidate(ref, overlap / len(wanted)))
        return tuple(sorted(scored, key=lambda item: item.score, reverse=True)[:limit])

    async def vector_search(self, vector, model, kinds, *, limit, context_ids=None) -> tuple[Candidate, ...]:
        scored = [Candidate(ref, _cosine(vector, stored)) for ref, _, _, _ in self._texts(context_ids, kinds)
                  if (stored := self._embeddings.get((ref, model)))]
        return tuple(sorted(scored, key=lambda item: item.score, reverse=True)[:limit])

    async def recent(self, kinds, *, limit, context_ids=None) -> tuple[Candidate, ...]:
        dated = sorted(self._texts(context_ids, kinds), key=lambda item: item[2], reverse=True)[:limit]
        return tuple(Candidate(ref, 1 / (rank + 1)) for rank, (ref, *_) in enumerate(dated))

    async def get_cursor(self, name: str) -> int:
        return self._cursors.get(name, 0)

    async def set_cursor(self, name: str, value: int) -> None:
        self._cursors[name] = value

