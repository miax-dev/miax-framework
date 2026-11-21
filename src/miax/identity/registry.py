"""Process-local identity registry.

``Identity`` values are minted only here. Callers compare, hash, and store
``str(identity)``. That text is a UUID and is the only form that crosses a
storage or log boundary. The durable flag on a type is recorded, not persisted.
"""

from dataclasses import dataclass, replace
import re
from typing import Literal
from uuid import uuid4

_TYPE_ID = re.compile(r'^[a-z][a-z0-9_.-]*/[1-9][0-9]*$')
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


class IdentityRegistry:
    """Mint identities and remember who is accountable for them.

    The constructor creates one root authority. Its issuer is itself. Root may
    register types and issue identities. The registry does not hold the live
    object, a callback, or a capability list, and it dies with the process.
    """

    def __init__(self):
        root = Identity(str(uuid4()), _mint=_MINT)
        self._root = root
        self._records = {root: Issuance(root, _ROOT_TYPE, root, 1, 'active')}
        self._by_text = {str(root): root}
        self._types: dict[str, TypeRegistration] = {}
        self._issued: dict[Identity, list[Identity]] = {}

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
        if type_id not in self._types:
            raise IdentityError('unknown_type', f'Unknown type: {type_id}.')
        identity = Identity(str(uuid4()), _mint=_MINT)
        self._records[identity] = Issuance(identity, type_id, issuer, 1, 'active')
        self._by_text[str(identity)] = identity
        self._issued.setdefault(issuer, []).append(identity)
        return identity

    def resolve(self, identity: Identity | str) -> Issuance:
        """Return the issuance for an active or retired identity."""
        if isinstance(identity, str):
            found = self._by_text.get(identity)
            if found is None:
                raise IdentityError('unknown_identity', f'Unknown identity: {identity!r}.')
            return self._records[found]
        return self._record(identity)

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
        record = self._records[identity]
        if record.state == 'retired':
            return
        self._records[identity] = replace(record, state='retired')
        for child in tuple(self._issued.get(identity, ())):
            self._cascade(child)
