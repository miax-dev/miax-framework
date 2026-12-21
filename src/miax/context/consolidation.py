"""Background consolidation: embeddings, memory and topic extraction, and compaction.

Consolidation only adds records. Originals are never deleted; corrections supersede.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import json
import logging
import re
from typing import Any, Protocol

from .records import Entry, RecordRef, estimate_tokens
from .service import ContextService

log = logging.getLogger(__name__)


class Completer(Protocol):
    async def complete(self, system: str, prompt: str) -> str: ...


@dataclass(frozen=True)
class NeuralCompleter:
    engine: Any
    connection: Any
    model: str

    async def complete(self, system: str, prompt: str) -> str:
        from miax.neural.text.generation import TextGeneration
        from miax.neural.text.messages import Message

        message = await self.engine.infer(TextGeneration(
            self.connection, self.model, (Message('system', system), Message('user', prompt)))).result()
        return message.content


@dataclass(frozen=True)
class ConsolidationPolicy:
    min_entries: int = 6
    batch_entries: int = 40
    compact_after_tokens: int = 8000
    keep_recent_tokens: int = 3000
    interval: float = 60.0
    embed_batch: int = 64


EXTRACT = """You maintain the long-term memory of an assistant.
From the new conversation entries, extract only durable knowledge worth keeping:
preferences, decisions, facts about people, projects and commitments. Ignore chit-chat.
If a new fact corrects an existing memory, set "supersedes" to that memory's id.
Group the material under short topic titles; reuse an existing topic title when it fits.
Reply with JSON only:
{"memories": [{"content": str, "kind": "fact"|"preference"|"decision"|"commitment", "supersedes": str|null,
  "topics": [str], "entities": [str]}],
 "topics": [{"title": str, "description": str}],
 "entry_topics": [str]}"""

SUMMARIZE = """Summarize this assistant working history for later continuation.
Keep decisions, open tasks, commitments, names, numbers and unresolved questions. Be concise.
If a previous summary is given, produce one updated summary that replaces it."""


def parse_json(text: str) -> dict:
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if not match:
        raise ValueError('No JSON object in model output.')
    value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError('Model output is not a JSON object.')
    return value


def _transcript(entries: Sequence[Entry]) -> str:
    return '\n'.join(f'[{item.seq}] {item.role}{f" ({item.author})" if item.author else ""}: {item.content}'
                     for item in entries if item.content.strip())


class Consolidator:
    def __init__(self, service: ContextService, completer: Completer | None = None, *,
                 policy: ConsolidationPolicy = ConsolidationPolicy()):
        self.service, self.completer, self.policy = service, completer, policy
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._unsubscribe = None

    def start(self) -> None:
        if self._task is None:
            self._unsubscribe = self.service.on_append(lambda *_: self._wake.set())
            self._task = asyncio.create_task(self._loop(), name='miax.context.consolidation')

    async def stop(self) -> None:
        if self._unsubscribe:
            self._unsubscribe()
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.wait_for(self._wake.wait(), self.policy.interval)
            except TimeoutError:
                pass
            self._wake.clear()
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception('Context consolidation failed', extra={'event': 'context.consolidation_failed'})

    async def run_once(self, *, force: bool = False) -> None:
        try:
            while await self.service.embed_pending(limit=self.policy.embed_batch):
                pass
        except Exception as error:
            # Recall degrades to keyword/entity/graph until embeddings are available again.
            log.warning('Embedding backfill unavailable: %s', type(error).__name__,
                        extra={'event': 'context.embedding_unavailable',
                               'attributes': {'code': getattr(error, 'code', type(error).__name__)}})
        if not self.completer:
            return
        for context in await self.service.contexts():
            await self.extract(context.id, force=force)
            await self.compact(context.id)

    async def extract(self, context_id: str, *, force: bool = False) -> int:
        cursor_name = f'extract:{context_id}'
        cursor = await self.service.store.get_cursor(cursor_name)
        entries = [item for item in await self.service.history(context_id, after=cursor,
                                                                limit=self.policy.batch_entries)
                   if item.role in ('user', 'assistant', 'event')]
        latest = (await self.service.history(context_id, after=cursor, limit=self.policy.batch_entries))
        if not latest or (len(entries) < self.policy.min_entries and not force):
            return 0
        topics = [item.title for item in await self.service.topics()][:80]
        related = await self.service.recall(_transcript(entries)[-2000:], kinds=('memory',), limit=10, rerank=False)
        prompt = json.dumps({
            'existing_topics': topics,
            'related_memories': [{'id': hit.ref.id, 'content': hit.content} for hit in related.hits],
            'entries': _transcript(entries)}, ensure_ascii=False)
        data = parse_json(await self.completer.complete(EXTRACT, prompt)) if entries else {}
        await self._apply(data, entries)
        await self.service.store.set_cursor(cursor_name, latest[-1].seq)
        return len(entries)

    async def _apply(self, data: dict, entries: Sequence[Entry]) -> None:
        sources = tuple(RecordRef('entry', item.id) for item in entries)
        for item in data.get('topics') or ():
            if isinstance(item, dict) and isinstance(item.get('title'), str) and item['title'].strip():
                await self.service.create_topic(item['title'], str(item.get('description') or ''),
                                                origin='consolidation')
        for title in data.get('entry_topics') or ():
            if isinstance(title, str) and title.strip():
                topic = await self.service.create_topic(title, origin='consolidation')
                await self.service.tag(topic.id, *sources)
        for item in data.get('memories') or ():
            if not isinstance(item, dict) or not isinstance(item.get('content'), str):
                continue
            supersedes = item.get('supersedes') if isinstance(item.get('supersedes'), str) else None
            if supersedes and not await self.service.store.get_memories([supersedes]):
                supersedes = None
            memory = await self.service.remember(item['content'], kind=str(item.get('kind') or 'fact'),
                                                 sources=sources, supersedes=supersedes)
            ref = RecordRef('memory', memory.id)
            for title in item.get('topics') or ():
                if isinstance(title, str) and title.strip():
                    await self.service.tag((await self.service.create_topic(title, origin='consolidation')).id, ref)
            for name in item.get('entities') or ():
                if isinstance(name, str) and name.strip():
                    await self.service.note_entity(name, refs=(ref, *sources[-3:]))

    async def compact(self, context_id: str) -> bool:
        """Summarize older history once it exceeds the policy, keeping recent entries verbatim."""
        history = await self.service.history(context_id)
        summaries = [item for item in history if item.role == 'summary']
        previous = summaries[-1] if summaries else None
        covered = int(previous.data.get('covers', [0, 0])[1]) if previous else 0
        pending = [item for item in history if item.seq > covered and item.role != 'summary']
        if sum(estimate_tokens(item.content) for item in pending) < self.policy.compact_after_tokens:
            return False
        kept, tail = 0, len(pending)
        while tail > 0 and kept + estimate_tokens(pending[tail - 1].content) <= self.policy.keep_recent_tokens:
            tail -= 1
            kept += estimate_tokens(pending[tail].content)
        while tail < len(pending) and pending[tail].role == 'tool':
            tail += 1
        chunk = pending[:tail]
        if not chunk:
            return False
        prompt = (f'Previous summary:\n{previous.content}\n\n' if previous else '') + _transcript(chunk)
        content = await self.completer.complete(SUMMARIZE, prompt)
        await self.service.summarize(context_id, content.strip(), first=1, last=chunk[-1].seq,
                                     author='miax.context.consolidation')
        return True
