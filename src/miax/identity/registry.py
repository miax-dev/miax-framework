"""Identity registry.

``Identity`` values are minted only here. Callers compare, hash, and store
``str(identity)``. That text is a UUID and is the only form that crosses a
storage or log boundary. A path saves types, issuances, and relations. Without
one, durable types can be registered but not issued.
"""

from dataclasses import dataclass, replace
from pathlib import Path
import re
import sqlite3
from typing import Literal
from uuid import uuid4

_TYPE_ID = re.compile(r'^[a-z][a-z0-9_.-]*/[1-9][0-9]*$')
_RELATION = re.compile(r'^[a-z][a-z0-9_-]{1,64}$')
_MINT = object()
_ROOT_TYPE = 'miax.identity.root/1'


class IdentityError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def validate_type_id(type_id: str) -> str:
    """Type IDs use the same ``name/N`` grammar as contracts."""
    if not isinstance(type_id, str) or not _TYPE_ID.match(type_id):
        raise IdentityError('invalid_type', f'Invalid type ID: {type_id!r}.')
    return type_id


class Identity:
    """Opaque identity. Compare and hash it; persist or log ``str(identity)``."""

    __slots__ = ('_text',)

    def __init__(self, text: str, *, _mint: object):
        if _mint is not _MINT:
            raise TypeError('Identities are minted by the registry.')
        self._text = text

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return f'Identity({self._text!r})'

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Identity) and self._text == other._text

    def __hash__(self) -> int:
        return hash(self._text)


@dataclass(frozen=True)
class TypeRegistration:
    """A kind of instance. A contract names a behavior; a type names instances."""

    type_id: str
    registrar: Identity
    can_issue: bool
    durable: bool


@dataclass(frozen=True)
class Issuance:
    """One identity, who issued it, and whether it is still live.

    ``issuer`` is the accountable authority the identity was issued to.
    ``generation`` is 1 in this slice. ``state`` is ``active`` or ``retired``.
    """

    identity: Identity
    type_id: str
    issuer: Identity
    generation: int
    state: Literal['active', 'retired']


@dataclass(frozen=True)
class Relation:
    """A named link between two identities. It does not change who issued either one."""

    source: Identity
    relation: str
    target: Identity


class IdentityRegistry:
    """Mint identities and remember who is accountable for them.

    The constructor creates one root authority, or reopens the saved one. Root
    may register types and issue identities. The registry does not hold the
    live object, a callback, or a capability list.
    """

    def __init__(self, path: str | Path | None = None):
        self.path = None if path is None else str(path)
        self._db: sqlite3.Connection | None = None
        self._records: dict[Identity, Issuance] = {}
        self._by_text: dict[str, Identity] = {}
        self._types: dict[str, TypeRegistration] = {}
        self._issued: dict[Identity, list[Identity]] = {}
        self._relations: list[Relation] = []
        if self.path is None:
            self._install_root(Identity(str(uuid4()), _mint=_MINT))
            return
        self._db = sqlite3.connect(self.path)
        self._db.row_factory = sqlite3.Row
        self._db.execute('PRAGMA foreign_keys = ON')
        self._ensure_schema()
        row = self._db.execute('SELECT identity FROM issuances WHERE type_id = ?', (_ROOT_TYPE,)).fetchone()
        if row is None:
            self._install_root(Identity(str(uuid4()), _mint=_MINT))
            self._persist_all()
        else:
            self._load()

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _install_root(self, root: Identity) -> None:
        self._root = root
        self._records = {root: Issuance(root, _ROOT_TYPE, root, 1, 'active')}
        self._by_text = {str(root): root}

    def _ensure_schema(self) -> None:
        assert self._db is not None
        self._db.executescript('''
            CREATE TABLE IF NOT EXISTS issuances (
                identity TEXT PRIMARY KEY, type_id TEXT NOT NULL, issuer TEXT NOT NULL,
                generation INTEGER NOT NULL, state TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS types (
                type_id TEXT PRIMARY KEY, registrar TEXT NOT NULL,
                can_issue INTEGER NOT NULL, durable INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS relations (
                source TEXT NOT NULL, relation TEXT NOT NULL, target TEXT NOT NULL,
                PRIMARY KEY (source, relation, target)
            );
        ''')

    def _load(self) -> None:
        assert self._db is not None
        rows = list(self._db.execute('SELECT * FROM issuances'))
        by_text = {row['identity']: Identity(row['identity'], _mint=_MINT) for row in rows}
        self._by_text = by_text
        self._records = {
            by_text[row['identity']]: Issuance(
                by_text[row['identity']], row['type_id'], by_text[row['issuer']], row['generation'], row['state'])
            for row in rows}
        roots = [record for record in self._records.values() if record.type_id == _ROOT_TYPE]
        if len(roots) != 1:
            raise IdentityError('conflict', 'A saved registry must contain one root authority.')
        self._root = roots[0].identity
        self._issued = {}
        for record in self._records.values():
            if record.identity != record.issuer:
                self._issued.setdefault(record.issuer, []).append(record.identity)
        self._types = {
            row['type_id']: TypeRegistration(row['type_id'], by_text[row['registrar']], bool(row['can_issue']), bool(row['durable']))
            for row in self._db.execute('SELECT * FROM types')}
        self._relations = [
            Relation(by_text[row['source']], row['relation'], by_text[row['target']])
            for row in self._db.execute('SELECT * FROM relations')]

    def _persist_all(self) -> None:
        if self._db is None:
            return
        with self._db:
            self._db.execute('DELETE FROM issuances')
            self._db.execute('DELETE FROM types')
            self._db.execute('DELETE FROM relations')
            self._db.executemany('INSERT INTO issuances VALUES (?, ?, ?, ?, ?)', (
                (str(record.identity), record.type_id, str(record.issuer), record.generation, record.state)
                for record in self._records.values()))
            self._db.executemany('INSERT INTO types VALUES (?, ?, ?, ?)', (
                (item.type_id, str(item.registrar), int(item.can_issue), int(item.durable))
                for item in self._types.values()))
            self._db.executemany('INSERT INTO relations VALUES (?, ?, ?)', (
                (str(item.source), item.relation, str(item.target)) for item in self._relations))

    def _save_issuance(self, record: Issuance) -> None:
        if self._db is None:
            return
        self._db.execute('INSERT INTO issuances VALUES (?, ?, ?, ?, ?) ON CONFLICT(identity) DO UPDATE SET state = excluded.state',
                         (str(record.identity), record.type_id, str(record.issuer), record.generation, record.state))
        self._db.commit()

    @property
    def root(self) -> Identity:
        return self._root

    def register_type(self, type_id: str, *, authority: Identity, can_issue: bool, durable: bool) -> TypeRegistration:
        """Record a type. The same definition may be registered again."""
        type_id = validate_type_id(type_id)
        if type(can_issue) is not bool or type(durable) is not bool:
            raise ValueError('can_issue and durable must be booleans.')
        self._require_active_authority(authority)
        registration = TypeRegistration(type_id, authority, can_issue, durable)
        existing = self._types.get(type_id)
        if existing is not None and existing != registration:
            raise IdentityError('conflict', f'Type {type_id} is already registered with a different definition.')
        self._types[type_id] = registration
        if self._db is not None:
            self._db.execute('INSERT INTO types VALUES (?, ?, ?, ?) ON CONFLICT(type_id) DO NOTHING',
                             (registration.type_id, str(registration.registrar), int(registration.can_issue), int(registration.durable)))
            self._db.commit()
        return registration

    def remove_type(self, type_id: str, *, authority: Identity) -> None:
        """Remove a type that has no active instances. Only its registrar may."""
        type_id = validate_type_id(type_id)
        self._require_active_authority(authority)
        existing = self._types.get(type_id)
        if existing is None:
            raise IdentityError('unknown_type', f'Unknown type: {type_id}.')
        if existing.registrar != authority:
            raise IdentityError('not_an_authority', f'Only the registrar can remove {type_id}.')
        if self._has_active_instances(type_id):
            raise IdentityError('conflict', f'Type {type_id} still has active instances.')
        del self._types[type_id]
        if self._db is not None:
            self._db.execute('DELETE FROM types WHERE type_id = ?', (type_id,))
            self._db.commit()

    def definition(self, type_id: str) -> TypeRegistration:
        type_id = validate_type_id(type_id)
        existing = self._types.get(type_id)
        if existing is None:
            raise IdentityError('unknown_type', f'Unknown type: {type_id}.')
        return existing

    def issue(self, type_id: str, *, issuer: Identity) -> Identity:
        """Mint one identity of a registered type. The issuer must be an active authority."""
        type_id = validate_type_id(type_id)
        self._require_active_authority(issuer)
        registration = self._types.get(type_id)
        if registration is None:
            raise IdentityError('unknown_type', f'Unknown type: {type_id}.')
        if registration.durable and self._db is None:
            raise IdentityError('not_durable', 'Durable identities require a saved registry.')
        identity = Identity(str(uuid4()), _mint=_MINT)
        record = Issuance(identity, type_id, issuer, 1, 'active')
        self._records[identity] = record
        self._by_text[str(identity)] = identity
        self._issued.setdefault(issuer, []).append(identity)
        self._save_issuance(record)
        return identity

    def resolve(self, identity: Identity | str) -> Issuance:
        """Return the issuance for an active or retired identity."""
        if isinstance(identity, str):
            found = self._by_text.get(identity)
            if found is None:
                raise IdentityError('unknown_identity', f'Unknown identity: {identity!r}.')
            return self._records[found]
        return self._record(identity)

    def issued_by(self, issuer: Identity, *, type_id: str | None = None,
                  state: Literal['active', 'retired'] | None = None) -> tuple[Issuance, ...]:
        """Identities this authority issued. The issuer itself is not included."""
        self._record(issuer)
        if type_id is not None:
            type_id = validate_type_id(type_id)
        records = [self._records[item] for item in self._issued.get(issuer, ())]
        return tuple(record for record in records
                     if (type_id is None or record.type_id == type_id)
                     and (state is None or record.state == state))

    def relate(self, source: Identity, relation: str, target: Identity) -> Relation:
        """Record a link. Issuance stays the only accountability relationship."""
        self._record(source)
        self._record(target)
        if not isinstance(relation, str) or not _RELATION.match(relation):
            raise IdentityError('invalid_relation', f'Invalid relation: {relation!r}.')
        edge = Relation(source, relation, target)
        if edge not in self._relations:
            self._relations.append(edge)
            if self._db is not None:
                self._db.execute('INSERT OR IGNORE INTO relations VALUES (?, ?, ?)',
                                 (str(source), relation, str(target)))
                self._db.commit()
        return edge

    def related(self, identity: Identity, relation: str | None = None) -> tuple[Relation, ...]:
        """Links where this identity is the source or the target."""
        self._record(identity)
        if relation is not None and (not isinstance(relation, str) or not _RELATION.match(relation)):
            raise IdentityError('invalid_relation', f'Invalid relation: {relation!r}.')
        return tuple(item for item in self._relations
                     if identity in {item.source, item.target} and (relation is None or item.relation == relation))

    def retire(self, identity: Identity, *, issuer: Identity) -> None:
        """Retire an identity. Only its issuer may, and that retirement cascades."""
        record = self._record(identity)
        if record.state == 'retired':
            raise IdentityError('retired', f'Identity {identity} is retired.')
        self._require_active_authority(issuer)
        if record.issuer != issuer:
            raise IdentityError('not_an_authority', 'Only the issuer can retire this identity.')
        self._cascade(identity)

    def _record(self, identity: object) -> Issuance:
        if not isinstance(identity, Identity):
            raise IdentityError('unknown_identity', f'Unknown identity: {identity!r}.')
        record = self._records.get(identity)
        if record is None:
            raise IdentityError('unknown_identity', f'Unknown identity: {identity!r}.')
        return record

    def _require_active_authority(self, identity: Identity) -> Issuance:
        record = self._record(identity)
        self._reject_cycle(record.identity)
        if record.state != 'active':
            raise IdentityError('retired', f'Identity {identity} is retired.')
        if not self._is_authority(record):
            raise IdentityError('not_an_authority', f'Identity {identity} is not an authority.')
        return record

    def _is_authority(self, record: Issuance) -> bool:
        if record.identity == self._root:
            return True
        registration = self._types.get(record.type_id)
        return registration is not None and registration.can_issue

    def _reject_cycle(self, start: Identity) -> None:
        """The issuer chain must reach root. Root is the only self-issuer."""
        seen: set[Identity] = set()
        current = start
        while True:
            if current in seen:
                raise IdentityError('cycle', 'Identity issuers form a cycle.')
            seen.add(current)
            issuer = self._records[current].issuer
            if issuer == current:
                if current != self._root:
                    raise IdentityError('cycle', 'Identity issuers form a cycle.')
                return
            current = issuer

    def _has_active_instances(self, type_id: str) -> bool:
        return any(record.type_id == type_id and record.state == 'active' and record.identity != self._root
                   for record in self._records.values())

    def _cascade(self, identity: Identity) -> None:
        changed: list[Issuance] = []
        self._mark_retired(identity, changed)
        if self._db is None or not changed:
            return
        with self._db:
            self._db.executemany(
                'INSERT INTO issuances VALUES (?, ?, ?, ?, ?) '
                'ON CONFLICT(identity) DO UPDATE SET state = excluded.state',
                ((str(record.identity), record.type_id, str(record.issuer), record.generation, record.state)
                 for record in changed))

    def _mark_retired(self, identity: Identity, changed: list[Issuance]) -> None:
        record = self._records[identity]
        if record.state == 'retired':
            return
        retired = replace(record, state='retired')
        self._records[identity] = retired
        changed.append(retired)
        for child in tuple(self._issued.get(identity, ())):
            self._mark_retired(child, changed)
