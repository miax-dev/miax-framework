"""SQLite storage for identity, compact context, memory and optional recordings."""

import json
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path
from threading import RLock
from time import time
from uuid import uuid4

from .records import AssistantIdentity, ContinuityNote, MemoryEntry, RecordedTurn, Recording, StateError, validate_text, memory_version



class SQLiteStateStore:
    """Caller-owned store. None selects an isolated in-memory database."""

    def __init__(self, path: Path | None = None, *, clock: Callable[[], float] = time):
        self.path, self.clock = path, clock
        self._db: sqlite3.Connection | None = None
        self._lock = RLock()

    def open(self):
        with self._lock:
            if self._db is not None:
                raise StateError('state_open', 'Assistant state is already open.')
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                descriptor = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
                os.close(descriptor)
                self.path.chmod(0o600)
            db = sqlite3.connect(self.path or ':memory:', check_same_thread=False)
            db.row_factory = sqlite3.Row
            try:
                version = db.execute('PRAGMA user_version').fetchone()[0]
                if version not in {0, 1}:
                    raise StateError('state_version', 'Assistant state needs a compatible storage version.')
                db.execute('PRAGMA foreign_keys=ON')
                with db:
                    db.executescript('''
                    CREATE TABLE IF NOT EXISTS assistants (id TEXT PRIMARY KEY, name TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS memories (
                      id TEXT PRIMARY KEY, assistant_id TEXT NOT NULL REFERENCES assistants(id),
                      key TEXT NOT NULL, content TEXT NOT NULL, updated_at REAL NOT NULL,
                      UNIQUE(assistant_id,key));
                    CREATE TABLE IF NOT EXISTS contexts (
                      id TEXT PRIMARY KEY, assistant_id TEXT NOT NULL REFERENCES assistants(id),
                      focus TEXT NOT NULL, outcome TEXT NOT NULL, terms TEXT NOT NULL,
                      input_hash TEXT NOT NULL, source TEXT, updated_at REAL NOT NULL);
                    CREATE INDEX IF NOT EXISTS context_owner ON contexts(assistant_id,updated_at);
                    CREATE TABLE IF NOT EXISTS context_sources (
                      assistant_id TEXT NOT NULL REFERENCES assistants(id),
                      context_id TEXT NOT NULL REFERENCES contexts(id) ON DELETE CASCADE,
                      source_kind TEXT NOT NULL, source_id TEXT NOT NULL,
                      PRIMARY KEY(context_id,source_kind,source_id));
                    CREATE INDEX IF NOT EXISTS context_source_lookup ON context_sources(assistant_id,source_kind,source_id);
                    CREATE TABLE IF NOT EXISTS recordings (
                      id TEXT PRIMARY KEY, assistant_id TEXT NOT NULL REFERENCES assistants(id),
                      title TEXT NOT NULL, created_at REAL NOT NULL, UNIQUE(id,assistant_id));
                    CREATE TABLE IF NOT EXISTS interactions (
                      assistant_id TEXT NOT NULL REFERENCES assistants(id), id TEXT NOT NULL,
                      PRIMARY KEY(assistant_id,id));
                    CREATE TABLE IF NOT EXISTS recorded_turns (
                      id TEXT NOT NULL, assistant_id TEXT NOT NULL, recording_id TEXT NOT NULL,
                      content TEXT NOT NULL, reply TEXT NOT NULL, connection_id TEXT NOT NULL,
                      model TEXT NOT NULL, created_at REAL NOT NULL,
                      PRIMARY KEY(assistant_id,id), FOREIGN KEY(recording_id,assistant_id)
                        REFERENCES recordings(id,assistant_id) ON DELETE CASCADE);
                    PRAGMA user_version=1;
                    ''')
            except BaseException:
                db.close()
                raise
            self._db = db

    def close(self):
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def _database(self) -> sqlite3.Connection:
        if self._db is None:
            raise StateError('state_unavailable', 'Assistant state is unavailable.')
        return self._db

    def identify(self, identity: AssistantIdentity):
        identifier = validate_text(identity.id, 128, 'Assistant ID')
        name = validate_text(identity.name, 128, 'Assistant name')
        with self._lock, self._database() as db:
            db.execute('INSERT INTO assistants VALUES (?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name', (identifier, name))

    def memories(self, assistant_id: str) -> list[MemoryEntry]:
        with self._lock:
            return [MemoryEntry(**dict(row)) for row in self._database().execute(
                'SELECT * FROM memories WHERE assistant_id=? ORDER BY updated_at DESC,id', (assistant_id,))]

    def remember(self, assistant_id: str, key: str, content: str, *, limit: int) -> MemoryEntry:
        key, content = validate_text(key, 80, 'Memory key'), validate_text(content, 4000, 'Memory')
        with self._lock, self._database() as db:
            existing = db.execute('SELECT id,content FROM memories WHERE assistant_id=? AND key=?', (assistant_id, key)).fetchone()
            if not existing and db.execute('SELECT count(*) FROM memories WHERE assistant_id=?', (assistant_id,)).fetchone()[0] >= limit:
                raise StateError('memory_full', 'The configured memory capacity has been reached.')
            if existing and existing['content'] != content:
                self._invalidate(db, assistant_id, 'memory', existing['id'])
            identifier = existing['id'] if existing else uuid4().hex
            now = self.clock()
            db.execute('''INSERT INTO memories VALUES (?,?,?,?,?) ON CONFLICT(assistant_id,key)
                       DO UPDATE SET content=excluded.content,updated_at=excluded.updated_at''', (identifier, assistant_id, key, content, now))
            return MemoryEntry(identifier, assistant_id, key, content, now)

    def forget_memory(self, assistant_id: str, identifier: str) -> bool:
        with self._lock, self._database() as db:
            self._invalidate(db, assistant_id, 'memory', identifier)
            return bool(db.execute('DELETE FROM memories WHERE assistant_id=? AND id=?', (assistant_id, identifier)).rowcount)

    def contexts(self, assistant_id: str) -> list[ContinuityNote]:
        with self._lock:
            return [ContinuityNote(**{**dict(row), 'terms': tuple(json.loads(row['terms'])), 'dependencies': tuple(
                    (source['source_kind'], source['source_id']) for source in self._database().execute(
                        'SELECT source_kind,source_id FROM context_sources WHERE assistant_id=? AND context_id=?', (assistant_id, row['id'])))}) for row in self._database().execute(
                'SELECT * FROM contexts WHERE assistant_id=? ORDER BY updated_at DESC,id DESC', (assistant_id,))]

    def forget_context(self, assistant_id: str, identifier: str) -> bool:
        with self._lock, self._database() as db:
            derived = self._invalidate(db, assistant_id, 'context', identifier)
            removed = db.execute('DELETE FROM contexts WHERE assistant_id=? AND id=?', (assistant_id, identifier)).rowcount
            return bool(derived or removed)

    def _invalidate(self, db: sqlite3.Connection, assistant_id: str, kind: str, identifier: str) -> bool:
        pending = [(kind, identifier)]
        visited = set()
        deleted = False
        while pending:
            source_kind, source_id = pending.pop()
            if (source_kind, source_id) in visited:
                continue
            visited.add((source_kind, source_id))
            children = db.execute('SELECT context_id FROM context_sources WHERE assistant_id=? AND source_kind=? AND source_id=?',
                                  (assistant_id, source_kind, source_id)).fetchall()
            for child in children:
                pending.append(('context', child['context_id']))
                deleted |= bool(db.execute('DELETE FROM contexts WHERE assistant_id=? AND id=?', (assistant_id, child['context_id'])).rowcount)
        return deleted

    def processed(self, assistant_id: str, interaction_id: str) -> bool:
        with self._lock:
            return self._database().execute('SELECT 1 FROM interactions WHERE assistant_id=? AND id=?', (assistant_id, interaction_id)).fetchone() is not None

    def create_recording(self, assistant_id: str, title: str) -> Recording:
        recording = Recording(uuid4().hex, assistant_id, validate_text(title, 80, 'Recording title'), self.clock())
        with self._lock, self._database() as db:
            db.execute('INSERT INTO recordings VALUES (?,?,?,?)', (recording.id, assistant_id, recording.title, recording.created_at))
        return recording

    def recordings(self, assistant_id: str) -> list[Recording]:
        with self._lock:
            return [Recording(**dict(row)) for row in self._database().execute(
                'SELECT * FROM recordings WHERE assistant_id=? ORDER BY created_at DESC,id', (assistant_id,))]

    def recording(self, assistant_id: str, identifier: str) -> Recording:
        with self._lock:
            row = self._database().execute('SELECT * FROM recordings WHERE assistant_id=? AND id=?', (assistant_id, identifier)).fetchone()
            if row is None:
                raise StateError('recording_not_found', 'The recording does not exist.')
            return Recording(**dict(row))

    def recorded_turns(self, assistant_id: str, identifier: str) -> list[RecordedTurn]:
        with self._lock:
            self.recording(assistant_id, identifier)
            return [RecordedTurn(**dict(row)) for row in self._database().execute(
                'SELECT * FROM recorded_turns WHERE assistant_id=? AND recording_id=? ORDER BY created_at,rowid', (assistant_id, identifier))]

    def delete_recording(self, assistant_id: str, identifier: str) -> bool:
        with self._lock, self._database() as db:
            return bool(db.execute('DELETE FROM recordings WHERE assistant_id=? AND id=?', (assistant_id, identifier)).rowcount)

    def commit_interaction(self, assistant_id: str, interaction_id: str, note: ContinuityNote | None,
                           recorded: RecordedTurn | None, *, max_notes: int, oldest: float,
                           versions: tuple[tuple[str, str, str], ...] = ()):
        """Commit continuity and optional recording together, exactly once."""
        with self._lock, self._database() as db:
            if self.processed(assistant_id, interaction_id):
                raise StateError('interaction_exists', 'This interaction has already been completed.')
            # A memory/context forgotten or changed during generation must not
            # reappear through a newly derived note. Recording remains optional
            # and independent of this retention decision.
            for kind, identifier, version in versions:
                if kind == 'memory':
                    row = db.execute('SELECT key,content FROM memories WHERE assistant_id=? AND id=?', (assistant_id, identifier)).fetchone()
                    if row is None or memory_version(row['key'], row['content']) != version:
                        note = None
                elif kind == 'context':
                    if not db.execute('SELECT 1 FROM contexts WHERE assistant_id=? AND id=?', (assistant_id, identifier)).fetchone():
                        note = None
            if note is not None and note.assistant_id != assistant_id:
                raise StateError('invalid_state', 'Context belongs to another assistant.')
            if recorded is not None:
                if recorded.assistant_id != assistant_id or recorded.id != interaction_id:
                    raise StateError('invalid_state', 'Recording belongs to another interaction.')
                self.recording(assistant_id, recorded.recording_id)
                db.execute('INSERT INTO recorded_turns VALUES (?,?,?,?,?,?,?,?)', (
                    recorded.id, assistant_id, recorded.recording_id, recorded.content,
                    recorded.reply, recorded.connection_id, recorded.model, recorded.created_at))
            if note is not None:
                db.execute('INSERT INTO contexts VALUES (?,?,?,?,?,?,?,?)', (
                    note.id, assistant_id, note.focus, note.outcome, json.dumps(note.terms),
                    note.input_hash, note.source, note.updated_at))
                db.executemany('INSERT INTO context_sources VALUES (?,?,?,?)',
                    [(assistant_id, note.id, kind, identifier) for kind, identifier in set(note.dependencies)])
            db.execute('DELETE FROM contexts WHERE assistant_id=? AND updated_at<?', (assistant_id, oldest))
            db.execute('''DELETE FROM contexts WHERE assistant_id=? AND id NOT IN
                       (SELECT id FROM contexts WHERE assistant_id=? ORDER BY updated_at DESC,rowid DESC LIMIT ?)''',
                       (assistant_id, assistant_id, max_notes))
            db.execute('INSERT INTO interactions VALUES (?,?)', (assistant_id, interaction_id))
