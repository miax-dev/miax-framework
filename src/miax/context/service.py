"""The central context and memory service.

The service owns every context. Agents attach to contexts as the single writer or as
readers; the context outlives the agent and can be handed to another agent.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import logging
from typing import Any

from miax.observe import span

from .recall import Embedder, Reranker, fuse
from .records import (
    Attachment, AttachmentMode, Context, ContextError, Entity, Entry, Memory, NewEntry, RecallHit, RecallResult,
    RecordKind, RecordRef, Relation, Topic, new_id, now,
)
from .store import ContextStore, words

log = logging.getLogger(__name__)

type AppendListener = Callable[[Context, tuple[Entry, ...]], None]

STRATEGY_WEIGHTS = {'keyword': 1.0, 'semantic': 1.0, 'entity': 0.8, 'graph': 0.5, 'recent': 0.3}


@dataclass(frozen=True)
class TopicView:
    topic: Topic
    memories: tuple[Memory, ...]
    entries: tuple[Entry, ...]
    contexts: tuple[Context, ...]


class ContextService:
    def __init__(self, store: ContextStore, *, device: str | None = None, embedder: Embedder | None = None,
                 reranker: Reranker | None = None):
        self.store, self.device = store, device
        self.embedder, self.reranker = embedder, reranker
        self._listeners: list[AppendListener] = []

    async def open(self) -> None:
        await self.store.open()

    async def close(self) -> None:
        await self.store.close()

    def on_append(self, listener: AppendListener) -> Callable[[], None]:
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    # Contexts

    async def create_context(self, kind: str, title: str, *, description: str = '', parent_id: str | None = None,
                             metadata: Mapping[str, Any] | None = None, id: str | None = None) -> Context:
        if not kind or not title:
            raise ContextError('invalid_context', 'A context needs a kind and a title.')
        if parent_id and not await self.store.get_context(parent_id):
            raise ContextError('unknown_context', f'Unknown parent context {parent_id}.')
        return await self.store.put_context(Context(id or new_id(), kind, title, description, parent_id,
                                                    metadata=dict(metadata or {}), device=self.device))

    async def ensure_context(self, id: str, kind: str, title: str, **details) -> Context:
        return await self.store.get_context(id) or await self.create_context(kind, title, id=id, **details)

    async def context(self, context_id: str) -> Context:
        found = await self.store.get_context(context_id)
        if not found:
            raise ContextError('unknown_context', f'Unknown context {context_id}.')
        return found

    async def contexts(self, *, kind: str | None = None, parent_id: str | None = None,
                       status: str | None = 'active') -> tuple[Context, ...]:
        return await self.store.list_contexts(kind=kind, parent_id=parent_id, status=status)

    async def update_context(self, context_id: str, **changes) -> Context:
        allowed = {'title', 'description', 'status', 'metadata', 'state'}
        if set(changes) - allowed:
            raise ContextError('invalid_context', f'Cannot change {sorted(set(changes) - allowed)}.')
        return await self.store.put_context(replace(await self.context(context_id), updated_at=now(), **changes))

    # Attachments: one writer, any number of readers

    async def attach(self, context_id: str, agent_id: str, mode: AttachmentMode = 'writer') -> Attachment:
        await self.context(context_id)
        if mode == 'writer':
            writer = await self.writer(context_id)
            if writer and writer != agent_id:
                raise ContextError('writer_conflict', f'Context {context_id} already has writer {writer}.')
        attachment = Attachment(context_id, agent_id, mode)
        await self.store.put_attachment(attachment)
        return attachment

    async def detach(self, context_id: str, agent_id: str) -> None:
        await self.store.remove_attachment(context_id, agent_id)

    async def writer(self, context_id: str) -> str | None:
        return next((item.agent_id for item in await self.store.attachments(context_id) if item.mode == 'writer'), None)

    async def hand_over(self, context_id: str, to_agent: str) -> None:
        """Move the writer role, for example to a newer version of the same agent."""
        if writer := await self.writer(context_id):
            await self.store.remove_attachment(context_id, writer)
        await self.attach(context_id, to_agent, 'writer')
        await self.append(context_id, [NewEntry('event', f'Context handed over to {to_agent}.',
                                                data={'handover': {'from': writer, 'to': to_agent}})])

    # Entries

    async def append(self, context_id: str, entries: Sequence[NewEntry], *, agent_id: str | None = None
                     ) -> tuple[Entry, ...]:
        with span('context.append', level=logging.DEBUG, logger=log, context_id=context_id, entries=len(entries)):
            context = await self.context(context_id)
            if agent_id is not None and (writer := await self.writer(context_id)) not in (None, agent_id):
                raise ContextError('not_writer', f'{agent_id} is not the writer of context {context_id}.')
            if context.status != 'active':
                raise ContextError('context_archived', f'Context {context_id} is archived.')
            created = await self.store.append(context_id, entries, device=self.device)
        for listener in tuple(self._listeners):
            try:
                listener(context, created)
            except Exception:
                log.exception('Context append listener failed', extra={'event': 'context.listener_failed'})
        return created

    async def history(self, context_id: str, *, after: int = 0, before: int | None = None,
                      limit: int | None = None, newest: bool = False) -> tuple[Entry, ...]:
        return await self.store.entries(context_id, after=after, before=before, limit=limit, newest=newest)

    async def summarize(self, context_id: str, content: str, *, first: int, last: int,
                        author: str | None = None) -> Entry:
        """Record a summary covering `first..last`. The covered entries remain stored."""
        (entry,) = await self.append(context_id, [NewEntry('summary', content, author, {'covers': [first, last]})])
        return entry

    # Topics: overlapping relevance labels

    async def create_topic(self, title: str, description: str = '', *, origin: str = 'agent') -> Topic:
        existing = await self.find_topic(title)
        if existing:
            return existing
        return await self.store.put_topic(Topic(new_id(), title.strip(), description, origin, self.device))

    async def find_topic(self, title: str) -> Topic | None:
        wanted = title.strip().casefold()
        return next((item for item in await self.store.list_topics() if item.title.casefold() == wanted), None)

    async def topics(self) -> tuple[Topic, ...]:
        return await self.store.list_topics()

    async def tag(self, topic_id: str, *refs: RecordRef) -> None:
        if not await self.store.get_topics([topic_id]):
            raise ContextError('unknown_topic', f'Unknown topic {topic_id}.')
        for ref in refs:
            await self.store.link_topic(topic_id, ref)

    async def open_topic(self, topic_id: str, *, limit: int = 20) -> TopicView:
        found = await self.store.get_topics([topic_id])
        if not found:
            raise ContextError('unknown_topic', f'Unknown topic {topic_id}.')
        members = await self.store.topic_members(topic_id)
        memory_ids = [ref.id for ref in members if ref.kind == 'memory']
        entry_ids = [ref.id for ref in members if ref.kind == 'entry']
        context_ids = [ref.id for ref in members if ref.kind == 'context']
        memories = tuple(item for item in await self.store.get_memories(memory_ids) if item.status == 'active')
        entries = tuple(sorted(await self.store.get_entries(entry_ids), key=lambda item: item.created_at))[-limit:]
        contexts = tuple([item for cid in context_ids if (item := await self.store.get_context(cid))])
        return TopicView(found[0], memories[:limit], entries, contexts)

    # Memory

    async def remember(self, content: str, *, kind: str = 'fact', sources: Sequence[RecordRef] = (),
                       confidence: float = 1.0, supersedes: str | None = None,
                       metadata: Mapping[str, Any] | None = None) -> Memory:
        if not content.strip():
            raise ContextError('invalid_memory', 'A memory needs content.')
        memory = Memory(new_id(), content.strip(), kind, confidence=confidence, supersedes=supersedes,
                        sources=tuple(sources), metadata=dict(metadata or {}), valid_from=now(), device=self.device)
        if supersedes:
            (old,) = await self.store.get_memories([supersedes]) or (None,)
            if old is None:
                raise ContextError('unknown_memory', f'Unknown memory {supersedes}.')
            await self.store.put_memory(old.changed(status='superseded', valid_to=now()))
            await self.store.relate(Relation(memory.id, 'updates', old.id))
            for topic in await self.store.topics_of(RecordRef('memory', old.id)):
                await self.store.link_topic(topic, RecordRef('memory', memory.id))
        return await self.store.put_memory(memory)

    async def forget(self, memory_id: str) -> Memory:
        (memory,) = await self.store.get_memories([memory_id]) or (None,)
        if memory is None:
            raise ContextError('unknown_memory', f'Unknown memory {memory_id}.')
        return await self.store.put_memory(memory.changed(status='forgotten', valid_to=now()))

    async def memories(self, *, status: str | None = 'active', limit: int | None = None) -> tuple[Memory, ...]:
        return await self.store.list_memories(status=status, limit=limit)

    async def relate(self, source_id: str, relation: str, target_id: str) -> None:
        await self.store.relate(Relation(source_id, relation, target_id))

    async def note_entity(self, name: str, *, kind: str = 'thing', aliases: Sequence[str] = (),
                          refs: Sequence[RecordRef] = ()) -> Entity:
        (entity,) = await self.store.find_entities([name]) or (None,)
        if entity is None:
            entity = await self.store.put_entity(Entity(new_id(), name.strip(), kind, tuple(aliases)))
        for ref in refs:
            await self.store.link_entity(entity.id, ref)
        return entity

    # Recall

    async def recall(self, query: str, *, kinds: Sequence[RecordKind] = ('memory', 'entry', 'topic'),
                     context_ids: Sequence[str] | None = None, limit: int = 10, rerank: bool = True) -> RecallResult:
        """Hybrid recall. A failing strategy is reported and skipped, never fatal."""
        with span('context.recall', level=logging.DEBUG, logger=log, limit=limit) as step:
            result = await self._recall(query, kinds, context_ids, limit, rerank)
            step.set(hits=len(result.hits), strategies=dict(result.strategies))
            return result

    async def _recall(self, query: str, kinds: Sequence[RecordKind], context_ids: Sequence[str] | None,
                      limit: int, rerank: bool) -> RecallResult:
        depth = max(limit * 3, 20)
        rankings, report = {}, {}

        async def run(name, call):
            try:
                rankings[name] = await call()
                report[name] = len(rankings[name])
            except Exception as error:
                log.warning('Recall strategy %s failed: %s', name, type(error).__name__, exc_info=error,
                            extra={'event': 'context.recall_degraded', 'attributes': {'strategy': name}})
                report[name] = getattr(error, 'code', type(error).__name__)

        await run('keyword', lambda: self.store.keyword_search(query, kinds, limit=depth, context_ids=context_ids))
        if self.embedder:
            async def semantic():
                (vector,) = await self.embedder.embed([query])
                return await self.store.vector_search(vector, self.embedder.model, kinds, limit=depth,
                                                      context_ids=context_ids)
            await run('semantic', semantic)
        await run('entity', lambda: self._entity_candidates(query, kinds))
        seeds = [item.ref for name in ('keyword', 'semantic') for item in rankings.get(name, ())[:5]]
        await run('graph', lambda: self._graph_candidates(seeds, kinds))
        await run('recent', lambda: self.store.recent(kinds, limit=depth, context_ids=context_ids))
        if not any(rankings.get(name) for name in ('keyword', 'semantic', 'entity')):
            rankings.pop('recent', None)
        fused = fuse(rankings, weights=STRATEGY_WEIGHTS)[:depth]
        hits = [hit for hit in await self._hits(fused) if context_ids is None or hit.ref.kind != 'entry'
                or hit.context_id in context_ids]
        if rerank and self.reranker and len(hits) > 1:
            try:
                ranked = await self.reranker.rerank(query, [hit.content for hit in hits])
                hits = [replace(hits[index], score=score, strategies=(*hits[index].strategies, 'rerank'))
                        for index, score in ranked]
                report['rerank'] = len(hits)
            except Exception as error:
                log.warning('Recall reranking failed: %s', type(error).__name__, exc_info=error,
                            extra={'event': 'context.recall_degraded', 'attributes': {'strategy': 'rerank'}})
                report['rerank'] = getattr(error, 'code', type(error).__name__)
        return RecallResult(tuple(hits[:limit]), report)

    async def _entity_candidates(self, query: str, kinds):
        terms = list(words(query)) + [query]
        entities = await self.store.find_entities(terms)
        refs = [ref for ref in await self.store.entity_members([item.id for item in entities]) if ref.kind in kinds]
        return tuple(_candidates(refs))

    async def _graph_candidates(self, seeds: Sequence[RecordRef], kinds):
        found: list[RecordRef] = []
        for seed in seeds:
            for relation in await self.store.relations(seed.id):
                other = relation.target_id if relation.source_id == seed.id else relation.source_id
                if 'memory' in kinds:
                    found.append(RecordRef('memory', other))
            for topic in await self.store.topics_of(seed):
                if 'topic' in kinds:
                    found.append(RecordRef('topic', topic))
        return tuple(_candidates(item for item in found if item not in seeds))

    async def _hits(self, fused) -> list[RecallHit]:
        ids = {kind: [ref.id for ref, *_ in fused if ref.kind == kind] for kind in ('entry', 'memory', 'topic')}
        entries = {item.id: item for item in await self.store.get_entries(ids['entry'])}
        memories = {item.id: item for item in await self.store.get_memories(ids['memory'])
                    if item.status == 'active'}
        topics = {item.id: item for item in await self.store.get_topics(ids['topic'])}
        hits = []
        for ref, score, strategies in fused:
            if ref.kind == 'entry' and (entry := entries.get(ref.id)):
                hits.append(RecallHit(ref, entry.content, score, strategies, entry.context_id, entry.created_at))
            elif ref.kind == 'memory' and (memory := memories.get(ref.id)):
                hits.append(RecallHit(ref, memory.content, score, strategies, created_at=memory.updated_at))
            elif ref.kind == 'topic' and (topic := topics.get(ref.id)):
                hits.append(RecallHit(ref, topic.description or topic.title, score, strategies,
                                      created_at=topic.updated_at, title=topic.title))
        return hits

    async def embed_pending(self, *, limit: int = 64) -> int:
        """Backfill embeddings. Returns how many records were embedded."""
        if not self.embedder:
            return 0
        pending = await self.store.missing_embeddings(self.embedder.model, limit=limit)
        if not pending:
            return 0
        vectors = await self.embedder.embed([text[:8000] for _, text in pending])
        for (ref, _), vector in zip(pending, vectors):
            await self.store.set_embedding(ref, self.embedder.model, vector)
        return len(pending)


def _candidates(refs) -> list:
    from .records import Candidate

    unique = list(dict.fromkeys(refs))
    return [Candidate(ref, 1 / (rank + 1)) for rank, ref in enumerate(unique)]
