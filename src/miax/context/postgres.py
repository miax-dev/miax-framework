"""PostgreSQL + pgvector context store (`pip install 'miax-framework[postgres]'`).

Vectors of any dimension share one table. Each embedding model gets a partial HNSW
index over a fixed-dimension cast, recorded in `miax_meta` on first use.
"""

from collections.abc import Sequence
import hashlib
import json
import re
from typing import Any

from .records import (
    Attachment, Candidate, Context, ContextError, Entity, Entry, Memory, NewEntry, RecordRef, Relation, Topic,
    new_id,
)
from .store import EMBEDDED_ROLES, words

SCHEMA_VERSION = 1
_CONFIG = re.compile(r'^[a-z_]+$')

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS miax_meta (key text PRIMARY KEY, value text NOT NULL);
CREATE TABLE IF NOT EXISTS miax_contexts (
  id text PRIMARY KEY, kind text NOT NULL, title text NOT NULL, description text NOT NULL DEFAULT '',
  parent_id text REFERENCES miax_contexts(id), status text NOT NULL DEFAULT 'active',
  metadata jsonb NOT NULL DEFAULT '{}', state jsonb NOT NULL DEFAULT '{}', device text,
  created_at timestamptz NOT NULL, updated_at timestamptz NOT NULL);
CREATE TABLE IF NOT EXISTS miax_entries (
  id text PRIMARY KEY, context_id text NOT NULL REFERENCES miax_contexts(id), seq bigint NOT NULL,
  role text NOT NULL, content text NOT NULL, author text, data jsonb NOT NULL DEFAULT '{}', device text,
  created_at timestamptz NOT NULL,
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('{config}', content)) STORED,
  UNIQUE (context_id, seq));
CREATE INDEX IF NOT EXISTS miax_entries_tsv ON miax_entries USING gin (tsv);
CREATE INDEX IF NOT EXISTS miax_entries_created ON miax_entries (created_at DESC);
CREATE TABLE IF NOT EXISTS miax_attachments (
  context_id text NOT NULL REFERENCES miax_contexts(id), agent_id text NOT NULL, mode text NOT NULL,
  attached_at timestamptz NOT NULL, PRIMARY KEY (context_id, agent_id));
CREATE UNIQUE INDEX IF NOT EXISTS miax_one_writer ON miax_attachments (context_id) WHERE mode = 'writer';
CREATE TABLE IF NOT EXISTS miax_topics (
  id text PRIMARY KEY, title text NOT NULL, description text NOT NULL DEFAULT '', origin text NOT NULL,
  device text, created_at timestamptz NOT NULL, updated_at timestamptz NOT NULL,
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('{config}', title || ' ' || description)) STORED);
CREATE UNIQUE INDEX IF NOT EXISTS miax_topics_title ON miax_topics (lower(title));
CREATE INDEX IF NOT EXISTS miax_topics_tsv ON miax_topics USING gin (tsv);
CREATE TABLE IF NOT EXISTS miax_topic_links (
  topic_id text NOT NULL REFERENCES miax_topics(id), kind text NOT NULL, record_id text NOT NULL,
  linked_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (topic_id, kind, record_id));
CREATE INDEX IF NOT EXISTS miax_topic_links_record ON miax_topic_links (kind, record_id);
CREATE TABLE IF NOT EXISTS miax_memories (
  id text PRIMARY KEY, content text NOT NULL, kind text NOT NULL, status text NOT NULL,
  confidence double precision NOT NULL, supersedes text, sources jsonb NOT NULL DEFAULT '[]',
  metadata jsonb NOT NULL DEFAULT '{}', valid_from timestamptz, valid_to timestamptz, device text,
  created_at timestamptz NOT NULL, updated_at timestamptz NOT NULL,
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('{config}', content)) STORED);
CREATE INDEX IF NOT EXISTS miax_memories_tsv ON miax_memories USING gin (tsv);
CREATE TABLE IF NOT EXISTS miax_entities (
  id text PRIMARY KEY, name text NOT NULL, kind text NOT NULL, aliases text[] NOT NULL DEFAULT '{{}}',
  created_at timestamptz NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS miax_entities_name ON miax_entities (lower(name));
CREATE TABLE IF NOT EXISTS miax_entity_links (
  entity_id text NOT NULL REFERENCES miax_entities(id), kind text NOT NULL, record_id text NOT NULL,
  PRIMARY KEY (entity_id, kind, record_id));
CREATE TABLE IF NOT EXISTS miax_relations (
  source_id text NOT NULL, relation text NOT NULL, target_id text NOT NULL,
  PRIMARY KEY (source_id, relation, target_id));
CREATE INDEX IF NOT EXISTS miax_relations_target ON miax_relations (target_id);
CREATE TABLE IF NOT EXISTS miax_embeddings (
  kind text NOT NULL, record_id text NOT NULL, model text NOT NULL, embedding vector NOT NULL,
  PRIMARY KEY (kind, record_id, model));
CREATE TABLE IF NOT EXISTS miax_cursors (name text PRIMARY KEY, value bigint NOT NULL);
"""

# Searchable record sources: (kind, table, content expression, time column, extra filter).
_SOURCES = {
    'entry': ('miax_entries', 'content', 'created_at', 'TRUE'),
    'memory': ('miax_memories', 'content', 'updated_at', "status = 'active'"),
    'topic': ('miax_topics', "title || E'\\n' || description", 'updated_at', 'TRUE'),
}


def _vector(values: Sequence[float]) -> str:
    return '[' + ','.join(repr(float(item)) for item in values) + ']'


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


class PostgresStore:
    def __init__(self, dsn: str, *, text_search: str = 'english', min_size: int = 1, max_size: int = 8):
        if not _CONFIG.match(text_search):
            raise ValueError('Invalid text search configuration name.')
        self.dsn, self.text_search = dsn, text_search
        self._sizes = (min_size, max_size)
        self._pool = None
        self._dimensions: dict[str, int] = {}

    async def open(self) -> None:
        try:
            import asyncpg
        except ImportError as error:
            raise ContextError('postgres_unavailable', "Install 'miax-framework[postgres]' for PostgreSQL.") from error

        async def init(connection):
            await connection.set_type_codec('jsonb', encoder=_json, decoder=json.loads, schema='pg_catalog')

        try:
            self._pool = await asyncpg.create_pool(self.dsn, min_size=self._sizes[0], max_size=self._sizes[1],
                                                   init=init)
        except (OSError, asyncpg.PostgresError) as error:
            raise ContextError('postgres_unavailable', f'PostgreSQL is unavailable: {error}') from error
        async with self._pool.acquire() as connection, connection.transaction():
            await connection.execute('SELECT pg_advisory_xact_lock(4242001)')
            await connection.execute(SCHEMA.replace('{config}', self.text_search).replace('{{}}', '{}'))
            await connection.execute(
                "INSERT INTO miax_meta VALUES ('schema_version', $1) ON CONFLICT (key) DO NOTHING",
                str(SCHEMA_VERSION))
            rows = await connection.fetch("SELECT key, value FROM miax_meta WHERE key LIKE 'embedding_dimensions:%'")
            self._dimensions = {row['key'].split(':', 1)[1]: int(row['value']) for row in rows}

    async def close(self) -> None:
        if self._pool:
            await self._pool.close()
            self._pool = None

    @property
    def pool(self):
        if self._pool is None:
            raise ContextError('store_closed', 'The PostgreSQL context store is not open.')
        return self._pool

    # Contexts

    @staticmethod
    def _context(row) -> Context:
        return Context(row['id'], row['kind'], row['title'], row['description'], row['parent_id'], row['status'],
                       row['metadata'], row['state'], row['device'], row['created_at'], row['updated_at'])

    async def put_context(self, context: Context) -> Context:
        await self.pool.execute(
            """INSERT INTO miax_contexts VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
               ON CONFLICT (id) DO UPDATE SET title=$3, description=$4, status=$6, metadata=$7, state=$8,
               updated_at=$11""",
            context.id, context.kind, context.title, context.description, context.parent_id, context.status,
            dict(context.metadata), dict(context.state), context.device, context.created_at, context.updated_at)
        return context

    async def get_context(self, context_id: str) -> Context | None:
        row = await self.pool.fetchrow('SELECT * FROM miax_contexts WHERE id = $1', context_id)
        return self._context(row) if row else None

    async def list_contexts(self, *, kind=None, parent_id=None, status=None) -> tuple[Context, ...]:
        rows = await self.pool.fetch(
            """SELECT * FROM miax_contexts WHERE ($1::text IS NULL OR kind = $1)
               AND ($2::text IS NULL OR parent_id = $2) AND ($3::text IS NULL OR status = $3)
               ORDER BY updated_at DESC""", kind, parent_id, status)
        return tuple(self._context(row) for row in rows)

    # Entries

    @staticmethod
    def _entry(row) -> Entry:
        return Entry(row['id'], row['context_id'], row['seq'], row['role'], row['content'], row['author'],
                     row['data'], row['device'], row['created_at'])

    async def append(self, context_id: str, entries: Sequence[NewEntry], *, device: str | None) -> tuple[Entry, ...]:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute('SELECT pg_advisory_xact_lock(hashtext($1))', context_id)
            if not await connection.fetchval('SELECT 1 FROM miax_contexts WHERE id = $1', context_id):
                raise ContextError('unknown_context', f'Unknown context {context_id}.')
            start = await connection.fetchval(
                'SELECT coalesce(max(seq), 0) FROM miax_entries WHERE context_id = $1', context_id)
            created = tuple(Entry(new_id(), context_id, start + offset, item.role, item.content, item.author,
                                  dict(item.data), device) for offset, item in enumerate(entries, 1))
            await connection.executemany(
                'INSERT INTO miax_entries (id, context_id, seq, role, content, author, data, device, created_at) '
                'VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)',
                [(item.id, item.context_id, item.seq, item.role, item.content, item.author, dict(item.data),
                  item.device, item.created_at) for item in created])
            await connection.execute('UPDATE miax_contexts SET updated_at = now() WHERE id = $1', context_id)
            return created

    async def entries(self, context_id: str, *, after: int = 0, before: int | None = None,
                      limit: int | None = None, newest: bool = False) -> tuple[Entry, ...]:
        rows = await self.pool.fetch(
            f"""SELECT * FROM miax_entries WHERE context_id = $1 AND seq > $2 AND ($3::bigint IS NULL OR seq < $3)
                ORDER BY seq {'DESC' if newest else 'ASC'} LIMIT $4""", context_id, after, before, limit)
        found = [self._entry(row) for row in rows]
        return tuple(reversed(found) if newest else found)

    async def get_entries(self, ids: Sequence[str]) -> tuple[Entry, ...]:
        rows = await self.pool.fetch('SELECT * FROM miax_entries WHERE id = ANY($1::text[])', list(ids))
        found = {row['id']: self._entry(row) for row in rows}
        return tuple(found[item] for item in ids if item in found)

    # Attachments

    async def put_attachment(self, attachment: Attachment) -> None:
        try:
            await self.pool.execute(
                """INSERT INTO miax_attachments VALUES ($1,$2,$3,$4)
                   ON CONFLICT (context_id, agent_id) DO UPDATE SET mode = $3""",
                attachment.context_id, attachment.agent_id, attachment.mode, attachment.attached_at)
        except Exception as error:
            if type(error).__name__ == 'UniqueViolationError':
                raise ContextError('writer_conflict', f'Context {attachment.context_id} already has a writer.') from error
            raise

    async def remove_attachment(self, context_id: str, agent_id: str) -> None:
        await self.pool.execute('DELETE FROM miax_attachments WHERE context_id = $1 AND agent_id = $2',
                                context_id, agent_id)

    async def attachments(self, context_id: str) -> tuple[Attachment, ...]:
        rows = await self.pool.fetch('SELECT * FROM miax_attachments WHERE context_id = $1', context_id)
        return tuple(Attachment(row['context_id'], row['agent_id'], row['mode'], row['attached_at']) for row in rows)

    # Topics

    @staticmethod
    def _topic(row) -> Topic:
        return Topic(row['id'], row['title'], row['description'], row['origin'], row['device'], row['created_at'],
                     row['updated_at'])

    async def put_topic(self, topic: Topic) -> Topic:
        row = await self.pool.fetchrow(
            """INSERT INTO miax_topics (id, title, description, origin, device, created_at, updated_at)
               VALUES ($1,$2,$3,$4,$5,$6,$7)
               ON CONFLICT (lower(title)) DO UPDATE SET description =
                 CASE WHEN miax_topics.description = '' THEN EXCLUDED.description ELSE miax_topics.description END
               RETURNING *""",
            topic.id, topic.title, topic.description, topic.origin, topic.device, topic.created_at, topic.updated_at)
        return self._topic(row)

    async def get_topics(self, ids: Sequence[str]) -> tuple[Topic, ...]:
        rows = await self.pool.fetch('SELECT * FROM miax_topics WHERE id = ANY($1::text[])', list(ids))
        found = {row['id']: self._topic(row) for row in rows}
        return tuple(found[item] for item in ids if item in found)

    async def list_topics(self) -> tuple[Topic, ...]:
        return tuple(self._topic(row) for row in await self.pool.fetch(
            'SELECT * FROM miax_topics ORDER BY updated_at DESC'))

    async def link_topic(self, topic_id: str, ref: RecordRef) -> None:
        async with self.pool.acquire() as connection, connection.transaction():
            inserted = await connection.execute(
                'INSERT INTO miax_topic_links (topic_id, kind, record_id) VALUES ($1,$2,$3) ON CONFLICT DO NOTHING',
                topic_id, ref.kind, ref.id)
            if inserted.endswith('1'):
                await connection.execute('UPDATE miax_topics SET updated_at = now() WHERE id = $1', topic_id)

    async def topic_members(self, topic_id: str) -> tuple[RecordRef, ...]:
        rows = await self.pool.fetch(
            'SELECT kind, record_id FROM miax_topic_links WHERE topic_id = $1 ORDER BY linked_at', topic_id)
        return tuple(RecordRef(row['kind'], row['record_id']) for row in rows)

    async def topics_of(self, ref: RecordRef) -> tuple[str, ...]:
        rows = await self.pool.fetch('SELECT topic_id FROM miax_topic_links WHERE kind = $1 AND record_id = $2',
                                     ref.kind, ref.id)
        return tuple(row['topic_id'] for row in rows)

    # Memories

    @staticmethod
    def _memory(row) -> Memory:
        return Memory(row['id'], row['content'], row['kind'], row['status'], row['confidence'], row['supersedes'],
                      tuple(RecordRef(kind, id) for kind, id in row['sources']), row['metadata'],
                      row['valid_from'], row['valid_to'], row['device'], row['created_at'], row['updated_at'])

    async def put_memory(self, memory: Memory) -> Memory:
        await self.pool.execute(
            """INSERT INTO miax_memories (id, content, kind, status, confidence, supersedes, sources, metadata,
                 valid_from, valid_to, device, created_at, updated_at)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)
               ON CONFLICT (id) DO UPDATE SET status=$4, confidence=$5, metadata=$8, valid_to=$10, updated_at=$13""",
            memory.id, memory.content, memory.kind, memory.status, memory.confidence, memory.supersedes,
            [[ref.kind, ref.id] for ref in memory.sources], dict(memory.metadata), memory.valid_from,
            memory.valid_to, memory.device, memory.created_at, memory.updated_at)
        return memory

    async def get_memories(self, ids: Sequence[str]) -> tuple[Memory, ...]:
        rows = await self.pool.fetch('SELECT * FROM miax_memories WHERE id = ANY($1::text[])', list(ids))
        found = {row['id']: self._memory(row) for row in rows}
        return tuple(found[item] for item in ids if item in found)

    async def list_memories(self, *, status='active', limit=None) -> tuple[Memory, ...]:
        rows = await self.pool.fetch(
            'SELECT * FROM miax_memories WHERE ($1::text IS NULL OR status = $1) ORDER BY updated_at DESC LIMIT $2',
            status, limit)
        return tuple(self._memory(row) for row in rows)

    # Entities and relations

    async def put_entity(self, entity: Entity) -> Entity:
        row = await self.pool.fetchrow(
            """INSERT INTO miax_entities VALUES ($1,$2,$3,$4,$5)
               ON CONFLICT (lower(name)) DO UPDATE SET aliases = miax_entities.aliases RETURNING *""",
            entity.id, entity.name, entity.kind, list(entity.aliases), entity.created_at)
        return Entity(row['id'], row['name'], row['kind'], tuple(row['aliases']), row['created_at'])

    async def find_entities(self, names: Sequence[str]) -> tuple[Entity, ...]:
        wanted = [name.casefold() for name in names]
        rows = await self.pool.fetch(
            """SELECT * FROM miax_entities WHERE lower(name) = ANY($1::text[])
               OR EXISTS (SELECT 1 FROM unnest(aliases) alias WHERE lower(alias) = ANY($1::text[]))""", wanted)
        return tuple(Entity(row['id'], row['name'], row['kind'], tuple(row['aliases']), row['created_at'])
                     for row in rows)

    async def link_entity(self, entity_id: str, ref: RecordRef) -> None:
        await self.pool.execute('INSERT INTO miax_entity_links VALUES ($1,$2,$3) ON CONFLICT DO NOTHING',
                                entity_id, ref.kind, ref.id)

    async def entity_members(self, entity_ids: Sequence[str]) -> tuple[RecordRef, ...]:
        rows = await self.pool.fetch(
            'SELECT DISTINCT kind, record_id FROM miax_entity_links WHERE entity_id = ANY($1::text[])',
            list(entity_ids))
        return tuple(RecordRef(row['kind'], row['record_id']) for row in rows)

    async def relate(self, relation: Relation) -> None:
        await self.pool.execute('INSERT INTO miax_relations VALUES ($1,$2,$3) ON CONFLICT DO NOTHING',
                                relation.source_id, relation.relation, relation.target_id)

    async def relations(self, record_id: str) -> tuple[Relation, ...]:
        rows = await self.pool.fetch(
            'SELECT * FROM miax_relations WHERE source_id = $1 OR target_id = $1', record_id)
        return tuple(Relation(row['source_id'], row['relation'], row['target_id']) for row in rows)

    # Embeddings and search

    async def _ensure_index(self, model: str, dimensions: int) -> None:
        known = self._dimensions.get(model)
        if known == dimensions:
            return
        if known is not None:
            raise ContextError('embedding_dimensions', f'{model} vectors have {known} dimensions, not {dimensions}.')
        name = 'miax_embeddings_' + hashlib.sha256(model.encode()).hexdigest()[:12]
        literal = model.replace("'", "''")
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                "INSERT INTO miax_meta VALUES ($1, $2) ON CONFLICT (key) DO NOTHING",
                f'embedding_dimensions:{model}', str(dimensions))
            stored = int(await connection.fetchval('SELECT value FROM miax_meta WHERE key = $1',
                                                   f'embedding_dimensions:{model}'))
            if stored != dimensions:
                raise ContextError('embedding_dimensions', f'{model} vectors have {stored} dimensions.')
            if dimensions <= 2000:
                await connection.execute(
                    f"CREATE INDEX IF NOT EXISTS {name} ON miax_embeddings USING hnsw "
                    f"((embedding::vector({dimensions})) vector_cosine_ops) WHERE model = '{literal}'")
        self._dimensions[model] = dimensions

    async def set_embedding(self, ref: RecordRef, model: str, vector: Sequence[float]) -> None:
        await self._ensure_index(model, len(vector))
        await self.pool.execute(
            """INSERT INTO miax_embeddings VALUES ($1,$2,$3,$4::vector)
               ON CONFLICT (kind, record_id, model) DO UPDATE SET embedding = EXCLUDED.embedding""",
            ref.kind, ref.id, model, _vector(vector))

    async def missing_embeddings(self, model: str, *, limit: int) -> tuple[tuple[RecordRef, str], ...]:
        rows = await self.pool.fetch(
            """SELECT kind, id, text FROM (
                 SELECT 'entry' AS kind, id, content AS text, created_at AS at FROM miax_entries
                   WHERE role = ANY($2::text[]) AND content <> ''
                 UNION ALL SELECT 'memory', id, content, updated_at FROM miax_memories WHERE status = 'active'
                 UNION ALL SELECT 'topic', id, title || E'\\n' || description, updated_at FROM miax_topics
               ) pending
               WHERE NOT EXISTS (SELECT 1 FROM miax_embeddings e
                                 WHERE e.kind = pending.kind AND e.record_id = pending.id AND e.model = $1)
               ORDER BY at DESC LIMIT $3""", model, sorted(EMBEDDED_ROLES), limit)
        return tuple((RecordRef(row['kind'], row['id']), row['text']) for row in rows)

    def _scoped(self, kind: str, context_ids) -> str:
        return 'context_id = ANY($3::text[])' if kind == 'entry' and context_ids is not None else 'TRUE'

    async def keyword_search(self, query, kinds, *, limit, context_ids=None) -> tuple[Candidate, ...]:
        terms = sorted(words(query))
        if not terms:
            return ()
        expression = ' | '.join(terms)
        parts = []
        for kind in kinds:
            table, _, _, condition = _SOURCES[kind]
            parts.append(f"""SELECT '{kind}' AS kind, id, ts_rank(tsv, q) AS score
                             FROM {table}, to_tsquery('{self.text_search}', $1) q
                             WHERE tsv @@ q AND {condition} AND {self._scoped(kind, context_ids)}""")
        rows = await self.pool.fetch(' UNION ALL '.join(parts) + ' ORDER BY score DESC LIMIT $2',
                                     expression, limit, *(() if context_ids is None else (list(context_ids),)))
        return tuple(Candidate(RecordRef(row['kind'], row['id']), float(row['score'])) for row in rows)

    async def vector_search(self, vector, model, kinds, *, limit, context_ids=None) -> tuple[Candidate, ...]:
        dimensions = self._dimensions.get(model)
        if dimensions is None:
            return ()
        if len(vector) != dimensions:
            raise ContextError('embedding_dimensions', f'{model} vectors have {dimensions} dimensions.')
        cast = f'vector({dimensions})'
        rows = await self.pool.fetch(
            f"""SELECT kind, record_id, 1 - (embedding::{cast} <=> $1::{cast}) AS score FROM miax_embeddings
                WHERE model = $2 AND kind = ANY($3::text[])
                ORDER BY embedding::{cast} <=> $1::{cast} LIMIT $4""",
            _vector(vector), model, list(kinds), limit * 3)
        candidates = [Candidate(RecordRef(row['kind'], row['record_id']), float(row['score'])) for row in rows]
        candidates = await self._live(candidates, context_ids)
        return tuple(candidates[:limit])

    async def _live(self, candidates: list[Candidate], context_ids) -> list[Candidate]:
        """Drop superseded memories and, when scoped, entries outside the requested contexts."""
        memory_ids = [item.ref.id for item in candidates if item.ref.kind == 'memory']
        entry_ids = [item.ref.id for item in candidates if item.ref.kind == 'entry']
        active = {row['id'] for row in await self.pool.fetch(
            "SELECT id FROM miax_memories WHERE id = ANY($1::text[]) AND status = 'active'", memory_ids)}
        allowed = None
        if context_ids is not None:
            allowed = {row['id'] for row in await self.pool.fetch(
                'SELECT id FROM miax_entries WHERE id = ANY($1::text[]) AND context_id = ANY($2::text[])',
                entry_ids, list(context_ids))}
        return [item for item in candidates
                if (item.ref.kind != 'memory' or item.ref.id in active)
                and (item.ref.kind != 'entry' or allowed is None or item.ref.id in allowed)]

    async def recent(self, kinds, *, limit, context_ids=None) -> tuple[Candidate, ...]:
        parts = []
        for kind in kinds:
            table, _, at, condition = _SOURCES[kind]
            parts.append(f"""SELECT '{kind}' AS kind, id, {at} AS at FROM {table}
                             WHERE {condition} AND {self._scoped(kind, context_ids).replace('$3', '$2')}""")
        rows = await self.pool.fetch(' UNION ALL '.join(parts) + ' ORDER BY at DESC LIMIT $1',
                                     limit, *(() if context_ids is None else (list(context_ids),)))
        return tuple(Candidate(RecordRef(row['kind'], row['id']), 1 / (rank + 1)) for rank, row in enumerate(rows))

    async def get_cursor(self, name: str) -> int:
        return await self.pool.fetchval('SELECT value FROM miax_cursors WHERE name = $1', name) or 0

    async def set_cursor(self, name: str, value: int) -> None:
        await self.pool.execute(
            'INSERT INTO miax_cursors VALUES ($1,$2) ON CONFLICT (name) DO UPDATE SET value = $2', name, value)

