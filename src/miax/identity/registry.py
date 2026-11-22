"""Optional identity registry.

Use it only for identities that need tracking, saving or linking. It records a
type, an active/retired state and named relations. It does not mint identities
for other components, decide who may create them, or own any live object.

With a path, the registry holds the SQLite database exclusively until
``close``: a second registry on the same file is refused with ``in_use``. Each
change is committed before the in-memory view is updated, so a failed write
leaves both unchanged.
"""

from dataclasses import dataclass, replace
from pathlib import Path
import re
import sqlite3
from typing import Literal

from .value import Identity

_TYPE_ID = re.compile(r'^[a-z][a-z0-9_.-]*/[1-9][0-9]*$')
_RELATION = re.compile(r'^[a-z][a-z0-9_-]{0,63}$')

State = Literal['active', 'retired']


class IdentityError(Exception):
    """Codes: ``invalid_type``, ``invalid_relation``, ``unknown_identity``, ``conflict``, ``in_use``, ``closed``."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def validate_type_id(type_id: str) -> str:
    """Type IDs use the same ``name/N`` grammar as contracts."""
    if not isinstance(type_id, str) or not _TYPE_ID.match(type_id):
        raise IdentityError('invalid_type', f'Invalid type ID: {type_id!r}.')
    return type_id


@dataclass(frozen=True)
class Record:
    """One tracked identity: what kind it is and whether it is still in use."""

    identity: Identity
    type_id: str
    state: State = 'active'


@dataclass(frozen=True)
class Relation:
    """A named link between two tracked identities."""

    source: Identity
    relation: str
    target: Identity


class IdentityRegistry:
    """Track identities in memory, or in a SQLite file this registry owns."""

    def __init__(self, path: str | Path | None = None):
        self.path = None if path is None else str(path)
        self._db: sqlite3.Connection | None = None
        self._records: dict[Identity, Record] = {}
        self._relations: dict[Relation, None] = {}
        self._closed = False
        if self.path is None:
            return
        db = sqlite3.connect(self.path, timeout=0, isolation_level=None)
        try:
            db.execute('PRAGMA locking_mode = EXCLUSIVE')
            # Take the lock first; exclusive locking mode keeps it until close.
            db.execute('BEGIN EXCLUSIVE')
            db.execute('COMMIT')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS identity_records (
                    identity TEXT PRIMARY KEY, type_id TEXT NOT NULL, state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS identity_relations (
                    source TEXT NOT NULL REFERENCES identity_records(identity) ON DELETE CASCADE,
                    relation TEXT NOT NULL,
                    target TEXT NOT NULL REFERENCES identity_records(identity) ON DELETE CASCADE,
                    PRIMARY KEY (source, relation, target)
                );
            ''')
            rows = db.execute('SELECT identity, type_id, state FROM identity_records').fetchall()
            links = db.execute('SELECT source, relation, target FROM identity_relations').fetchall()
        except sqlite3.OperationalError as error:
            db.close()
            if 'locked' in str(error):
                raise IdentityError('in_use', f'Another registry already owns {self.path}.') from error
            raise
        db.execute('PRAGMA foreign_keys = ON')
        self._db = db
        for identity, type_id, state in rows:
            self._records[Identity(identity)] = Record(Identity(identity), type_id, state)
        for source, relation, target in links:
            self._relations[Relation(Identity(source), relation, Identity(target))] = None

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def issue(self, type_id: str) -> Identity:
        """Create a fresh identity and track it."""
        return self.record(Identity.new(), type_id).identity

    def record(self, identity: Identity, type_id: str) -> Record:
        """Track an existing identity. Recording the same identity and type again is a no-op."""
        self._require_open()
        identity = _identity(identity)
        type_id = validate_type_id(type_id)
        existing = self._records.get(identity)
        if existing is not None:
            if existing.type_id != type_id:
                raise IdentityError('conflict', f'{identity} is already recorded as {existing.type_id}.')
            return existing
        record = Record(identity, type_id)
        self._write('INSERT INTO identity_records VALUES (?, ?, ?)', (str(identity), type_id, record.state))
        self._records[identity] = record
        return record

    def resolve(self, identity: Identity | str) -> Record:
        record = self._records.get(Identity(identity) if isinstance(identity, str) else identity)
        if record is None:
            raise IdentityError('unknown_identity', f'Unknown identity: {identity!s}.')
        return record

    def records(self, *, type_id: str | None = None, state: State | None = None) -> tuple[Record, ...]:
        if type_id is not None:
            validate_type_id(type_id)
        return tuple(record for record in self._records.values()
                     if (type_id is None or record.type_id == type_id) and (state is None or record.state == state))

    def retire(self, identity: Identity) -> Record:
        """Mark an identity as no longer in use. Retiring twice is a no-op."""
        self._require_open()
        record = self.resolve(identity)
        if record.state == 'retired':
            return record
        retired = replace(record, state='retired')
        self._write('UPDATE identity_records SET state = ? WHERE identity = ?', ('retired', str(record.identity)))
        self._records[record.identity] = retired
        return retired

    def forget(self, identity: Identity) -> None:
        """Stop tracking an identity and drop its relations."""
        self._require_open()
        record = self.resolve(identity)
        self._write('DELETE FROM identity_records WHERE identity = ?', (str(record.identity),))
        del self._records[record.identity]
        for link in [link for link in self._relations if record.identity in (link.source, link.target)]:
            del self._relations[link]

    def relate(self, source: Identity, relation: str, target: Identity) -> Relation:
        self._require_open()
        link = Relation(self.resolve(source).identity, _relation(relation), self.resolve(target).identity)
        if link not in self._relations:
            self._write('INSERT INTO identity_relations VALUES (?, ?, ?)', (str(source), relation, str(target)))
            self._relations[link] = None
        return link

    def unrelate(self, source: Identity, relation: str, target: Identity) -> None:
        self._require_open()
        link = Relation(_identity(source), _relation(relation), _identity(target))
        if link in self._relations:
            self._write('DELETE FROM identity_relations WHERE source = ? AND relation = ? AND target = ?',
                        (str(source), relation, str(target)))
            del self._relations[link]

    def related(self, identity: Identity, relation: str | None = None) -> tuple[Relation, ...]:
        """Links where this identity is the source or the target."""
        identity = self.resolve(identity).identity
        if relation is not None:
            _relation(relation)
        return tuple(link for link in self._relations
                     if identity in (link.source, link.target) and (relation is None or link.relation == relation))

    def _write(self, statement: str, parameters: tuple) -> None:
        if self._db is None:
            return
        self._db.execute('BEGIN IMMEDIATE')
        try:
            self._db.execute(statement, parameters)
        except BaseException:
            self._db.execute('ROLLBACK')
            raise
        self._db.execute('COMMIT')

    def _require_open(self) -> None:
        if self._closed:
            raise IdentityError('closed', 'The identity registry is closed.')


def _identity(value: object) -> Identity:
    if not isinstance(value, Identity):
        raise TypeError('Expected an Identity.')
    return value


def _relation(value: object) -> str:
    if not isinstance(value, str) or not _RELATION.match(value):
        raise IdentityError('invalid_relation', f'Invalid relation: {value!r}.')
    return value
