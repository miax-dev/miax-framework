"""A shared work board: what is being done, by whom, and how it turned out."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
import json
from typing import Any, Literal, Protocol

from miax.context.records import new_id, now

from .profiles import AgentError

type WorkStatus = Literal['open', 'in_progress', 'blocked', 'done', 'cancelled']
WORK_STATUSES = ('open', 'in_progress', 'blocked', 'done', 'cancelled')


@dataclass(frozen=True)
class WorkItem:
    id: str
    title: str
    description: str = ''
    status: WorkStatus = 'open'
    owner: str | None = None
    created_by: str | None = None
    parent_id: str | None = None
    context_id: str | None = None
    result: str | None = None
    notes: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)


class WorkBoard(Protocol):
    async def open(self) -> None: ...
    async def close(self) -> None: ...
    async def put(self, item: WorkItem) -> WorkItem: ...
    async def get(self, item_id: str) -> WorkItem | None: ...
    async def items(self, *, status: Sequence[str] | None = None, owner: str | None = None,
                    parent_id: str | None = None) -> tuple[WorkItem, ...]: ...


class InMemoryWorkBoard:
    def __init__(self):
        self._items: dict[str, WorkItem] = {}

    async def open(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def put(self, item: WorkItem) -> WorkItem:
        self._items[item.id] = item
        return item

    async def get(self, item_id: str) -> WorkItem | None:
        return self._items.get(item_id)

    async def items(self, *, status=None, owner=None, parent_id=None) -> tuple[WorkItem, ...]:
        return tuple(item for item in sorted(self._items.values(), key=lambda value: value.created_at)
                     if (status is None or item.status in status) and (owner is None or item.owner == owner)
                     and (parent_id is None or item.parent_id == parent_id))


_SCHEMA = '''
CREATE TABLE IF NOT EXISTS miax_work_items (
    id text PRIMARY KEY, title text NOT NULL, description text NOT NULL DEFAULT '',
    status text NOT NULL, owner text, created_by text, parent_id text, context_id text, result text,
    notes jsonb NOT NULL DEFAULT '[]', metadata jsonb NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL, updated_at timestamptz NOT NULL);
CREATE INDEX IF NOT EXISTS miax_work_items_status ON miax_work_items (status, updated_at);
'''
_COLUMNS = ('id', 'title', 'description', 'status', 'owner', 'created_by', 'parent_id', 'context_id', 'result',
            'notes', 'metadata', 'created_at', 'updated_at')


class PostgresWorkBoard:
    """Stores items beside the context tables, sharing a ``PostgresStore`` pool."""

    def __init__(self, store):
        self.store = store

    async def open(self) -> None:
        async with self.store.pool.acquire() as connection:
            await connection.execute(_SCHEMA)

    async def close(self) -> None:
        pass

    @staticmethod
    def _item(row) -> WorkItem:
        values = dict(row)
        for key in ('notes', 'metadata'):
            if isinstance(values[key], str):
                values[key] = json.loads(values[key])
        values['notes'] = tuple(values['notes'])
        return WorkItem(**values)

    async def put(self, item: WorkItem) -> WorkItem:
        values = [getattr(item, name) for name in _COLUMNS]
        values[9], values[10] = list(item.notes), dict(item.metadata)
        updates = ', '.join(f'{name} = EXCLUDED.{name}' for name in _COLUMNS[1:])
        async with self.store.pool.acquire() as connection:
            await connection.execute(
                f'INSERT INTO miax_work_items ({", ".join(_COLUMNS)}) VALUES '
                f'({", ".join(f"${index}" for index in range(1, len(_COLUMNS) + 1))}) '
                f'ON CONFLICT (id) DO UPDATE SET {updates}', *values)
        return item

    async def get(self, item_id: str) -> WorkItem | None:
        async with self.store.pool.acquire() as connection:
            row = await connection.fetchrow('SELECT * FROM miax_work_items WHERE id = $1', item_id)
        return self._item(row) if row else None

    async def items(self, *, status=None, owner=None, parent_id=None) -> tuple[WorkItem, ...]:
        async with self.store.pool.acquire() as connection:
            rows = await connection.fetch(
                'SELECT * FROM miax_work_items WHERE ($1::text[] IS NULL OR status = ANY($1)) '
                'AND ($2::text IS NULL OR owner = $2) AND ($3::text IS NULL OR parent_id = $3) '
                'ORDER BY created_at', list(status) if status is not None else None, owner, parent_id)
        return tuple(self._item(row) for row in rows)


async def create_item(board: WorkBoard, title: str, *, created_by: str | None = None, **details) -> WorkItem:
    if not title:
        raise AgentError('invalid_work_item', 'A work item needs a title.')
    return await board.put(WorkItem(new_id(), title, created_by=created_by, **details))


async def update_item(board: WorkBoard, item_id: str, *, note: str | None = None, **changes) -> WorkItem:
    item = await board.get(item_id)
    if item is None:
        raise AgentError('unknown_work_item', f'Unknown work item {item_id}.')
    if 'status' in changes and changes['status'] not in WORK_STATUSES:
        raise AgentError('invalid_work_item', f'Unknown status {changes["status"]!r}.')
    notes = (*item.notes, note) if note else item.notes
    return await board.put(replace(item, **changes, notes=notes, updated_at=now()))
