"""In-process event delivery onto per-subscription queues.

``publish`` returns when every matching subscription has accepted the event.
It does not call a handler and it does not wait for ``pull``.
"""

import asyncio
from collections import deque
from dataclasses import dataclass
import math

from miax.identity import Identity, IdentityError, IdentityRegistry, validate_type_id

EVENT_ENGINE = 'miax.event/1'
SUBSCRIPTION_TYPE = 'miax.event.subscription/1'
_LAG = object()


class EventError(Exception):
    """A refused event operation, identified by a stable code.

    Codes: ``invalid_type``, ``unknown_type``, ``conflict``, ``invalid_event``,
    ``not_an_authority``, ``unknown_identity``, ``retired``, ``lagged``, ``closed``.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class EventType:
    """A registered event type. The definition is the type id and its registrar."""

    type_id: str
    registrar: Identity


@dataclass(frozen=True)
class Event:
    """One event: type, schema version 1, a JSON payload, and the origin identity."""

    type_id: str
    payload: object
    origin: Identity
    schema_version: int = 1


def _from_identity(error: IdentityError) -> EventError:
    code = error.code if error.code in {
        'invalid_type', 'unknown_type', 'conflict', 'not_an_authority', 'unknown_identity', 'retired',
    } else 'conflict'
    return EventError(code, str(error))


def _type_id(type_id: str) -> str:
    try:
        return validate_type_id(type_id)
    except IdentityError as error:
        raise _from_identity(error) from error


def _queue_size(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError('queue_size must be a positive integer.')
    return value


def _copy_payload(value: object, seen: set[int] | None = None) -> object:
    """Return a detached JSON value. Live objects and non-finite numbers are refused."""
    if seen is None:
        seen = set()
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise EventError('invalid_event', 'Event payload must be JSON-compatible.')
        return value
    if type(value) not in {list, dict}:
        raise EventError('invalid_event', 'Event payload must be JSON-compatible.')
    marker = id(value)
    if marker in seen:
        raise EventError('invalid_event', 'Event payload must be JSON-compatible.')
    seen.add(marker)
    if type(value) is list:
        copied = [_copy_payload(item, seen) for item in value]
    else:
        copied = {}
        for key, item in value.items():
            if type(key) is not str:
                raise EventError('invalid_event', 'Event payload must be JSON-compatible.')
            copied[key] = _copy_payload(item, seen)
    seen.remove(marker)
    return copied


class Subscription:
    """A subscriber's bounded queue for one exact event type."""

    def __init__(self, engine: 'EventEngine', identity: Identity, type_id: str, subscriber: Identity, queue_size: int):
        self._engine = engine
        self.identity, self.type_id, self.subscriber = identity, type_id, subscriber
        self._queue_size = queue_size
        self._items: deque[Event | object] = deque()
        self._signal: asyncio.Event | None = None

    def pull(self) -> Event | None:
        """Return the next event, or None when the queue is empty.

        A lag marker raises ``EventError('lagged')``. This does not block and
        does not wait for a later publish.
        """
        if not self._items:
            return None
        item = self._items.popleft()
        if item is _LAG:
            raise EventError('lagged', 'The subscriber fell behind. Subscribe again.')
        return item

    async def receive(self) -> Event:
        """Wait until the next event is queued. A lag marker raises ``EventError('lagged')``."""
        while True:
            if self._items:
                event = self.pull()
                if event is not None:
                    return event
            if self._engine._closed:
                raise EventError('closed', 'The Event Engine is closed.')
            if not self._engine._is_active(self):
                raise EventError('retired', f'Identity {self.identity} is retired.')
            if self._signal is None:
                self._signal = asyncio.Event()
            self._signal.clear()
            if self._items or self._engine._closed or not self._engine._is_active(self):
                continue
            await self._signal.wait()

    def cancel(self) -> None:
        """Retire this subscription identity. Other subscriptions are left in place."""
        self._engine._cancel(self)

    def _offer(self, event: Event) -> bool:
        if len(self._items) >= self._queue_size:
            return False
        # Each subscription stores its own payload so one owner cannot change another's.
        detached = Event(event.type_id, _copy_payload(event.payload), event.origin, event.schema_version)
        self._items.append(detached)
        self._wake()
        return True

    def _mark_lagged(self) -> None:
        # Drop everything this subscriber had not pulled, including the event that did not fit.
        self._items.clear()
        self._items.append(_LAG)
        self._wake()

    def _wake(self) -> None:
        if self._signal is not None:
            self._signal.set()


class EventEngine:
    """Match events to subscriptions and leave each copy on that subscription's queue."""

    def __init__(self, identities: IdentityRegistry | None = None, *, queue_size: int = 64):
        self.queue_size = _queue_size(queue_size)
        if identities is None:
            identities = IdentityRegistry()
        elif not isinstance(identities, IdentityRegistry):
            raise TypeError('identities must be an IdentityRegistry.')
        self._ensure_subscription_type(identities)
        self.identities = identities
        self._types: dict[str, EventType] = {}
        self._subscriptions: dict[Identity, Subscription] = {}
        self._by_type: dict[str, dict[Identity, Subscription]] = {}
        self._closed = False

    def bind(self, identities: IdentityRegistry) -> None:
        """Use this registry for later subscriptions when none are still open."""
        self._require_open()
        if not isinstance(identities, IdentityRegistry):
            raise TypeError('identities must be an IdentityRegistry.')
        if identities is not self.identities and self._has_open_subscription():
            raise EventError('conflict', 'Bind the identity registry before subscriptions are open.')
        self._ensure_subscription_type(identities)
        self.identities = identities

    def register_type(self, type_id: str, *, authority: Identity) -> EventType:
        """Register an event type. The same definition may be registered again."""
        self._require_open()
        type_id = _type_id(type_id)
        self._require_active_authority(authority)
        registration = EventType(type_id, authority)
        existing = self._types.get(type_id)
        if existing is not None and existing != registration:
            raise EventError('conflict', f'Type {type_id} is already registered with a different definition.')
        self._types[type_id] = existing or registration
        return self._types[type_id]

    def definition(self, type_id: str) -> EventType:
        type_id = _type_id(type_id)
        existing = self._types.get(type_id)
        if existing is None:
            raise EventError('unknown_type', f'Unknown type: {type_id}.')
        return existing

    def subscribe(self, type_id: str, *, subscriber: Identity) -> Subscription:
        """Mint ``miax.event.subscription/1`` for an active authority and give it a queue."""
        self._require_open()
        type_id = self._require_event_type(type_id)
        self._require_active_authority(subscriber)
        try:
            identity = self.identities.issue(SUBSCRIPTION_TYPE, issuer=subscriber)
        except IdentityError as error:
            raise _from_identity(error) from error
        subscription = Subscription(self, identity, type_id, subscriber, self.queue_size)
        self._subscriptions[identity] = subscription
        self._by_type.setdefault(type_id, {})[identity] = subscription
        return subscription

    def publish(self, event: Event) -> None:
        """Accept the event onto each matching active queue and return.

        A full queue clears that subscription only, leaves one lag marker, and
        retires it. Other subscribers still receive the event.
        """
        self._require_open()
        normalized = self._normalize(event)
        for subscription in tuple(self._by_type.get(normalized.type_id, {}).values()):
            if not self._is_active(subscription):
                self._detach(subscription)
                continue
            if subscription._offer(normalized):
                continue
            subscription._mark_lagged()
            self._retire_subscription(subscription)
            self._detach(subscription)

    def close(self) -> None:
        """Stop accepting events and retire subscriptions that are still open."""
        if self._closed:
            return
        self._closed = True
        for subscription in tuple(self._subscriptions.values()):
            if self._is_active(subscription):
                self._retire_subscription(subscription)
                self._detach(subscription)
            subscription._wake()

    def _require_open(self) -> None:
        if self._closed:
            raise EventError('closed', 'The Event Engine is closed.')

    def _ensure_subscription_type(self, identities: IdentityRegistry) -> None:
        # Same can_issue and durable is the same definition. The first registrar stays.
        try:
            current = identities.definition(SUBSCRIPTION_TYPE)
        except IdentityError as error:
            if error.code != 'unknown_type':
                raise _from_identity(error) from error
            identities.register_type(SUBSCRIPTION_TYPE, authority=identities.root, can_issue=False, durable=False)
            return
        if current.can_issue or current.durable:
            raise EventError('conflict', 'Event subscriptions cannot issue identities or outlive the process.')

    def _require_event_type(self, type_id: str) -> str:
        type_id = _type_id(type_id)
        if type_id not in self._types:
            raise EventError('unknown_type', f'Unknown type: {type_id}.')
        return type_id

    def _require_active_authority(self, identity: object) -> None:
        if not isinstance(identity, Identity):
            raise EventError('unknown_identity', f'Unknown identity: {identity!r}.')
        try:
            record = self.identities.resolve(identity)
        except IdentityError as error:
            raise _from_identity(error) from error
        if record.state != 'active':
            raise EventError('retired', f'Identity {identity} is retired.')
        if identity == self.identities.root:
            return
        try:
            registration = self.identities.definition(record.type_id)
        except IdentityError as error:
            raise _from_identity(error) from error
        if not registration.can_issue:
            raise EventError('not_an_authority', f'Identity {identity} is not an authority.')

    def _normalize(self, event: object) -> Event:
        if not isinstance(event, Event):
            raise EventError('invalid_event', 'An event needs a type, schema version 1, a JSON payload, and an origin.')
        type_id = self._require_event_type(event.type_id)
        if type(event.schema_version) is not int or event.schema_version != 1:
            raise EventError('invalid_event', 'Event schema version must be 1.')
        payload = _copy_payload(event.payload)
        if not isinstance(event.origin, Identity):
            raise EventError('invalid_event', 'Event origin must be an identity.')
        try:
            record = self.identities.resolve(event.origin)
        except IdentityError as error:
            raise _from_identity(error) from error
        if record.state != 'active':
            raise EventError('retired', f'Identity {event.origin} is retired.')
        return Event(type_id, payload, event.origin, 1)

    def _is_active(self, subscription: Subscription) -> bool:
        try:
            record = self.identities.resolve(subscription.identity)
        except IdentityError as error:
            if error.code != 'unknown_identity':
                raise _from_identity(error) from error
            return False
        return record.state == 'active'

    def _has_open_subscription(self) -> bool:
        return any(self._is_active(subscription) for subscription in self._subscriptions.values())

    def _cancel(self, subscription: Subscription) -> None:
        self._require_open()
        if not self._is_active(subscription):
            raise EventError('retired', f'Identity {subscription.identity} is retired.')
        self._retire_subscription(subscription)
        self._detach(subscription)
        subscription._wake()

    def _retire_subscription(self, subscription: Subscription) -> None:
        try:
            record = self.identities.resolve(subscription.identity)
        except IdentityError as error:
            if error.code == 'unknown_identity':
                return
            raise _from_identity(error) from error
        if record.state == 'retired':
            return
        try:
            self.identities.retire(subscription.identity, issuer=subscription.subscriber)
        except IdentityError as error:
            if error.code == 'retired':
                return
            raise _from_identity(error) from error

    def _detach(self, subscription: Subscription) -> None:
        matched = self._by_type.get(subscription.type_id)
        if matched is None:
            return
        matched.pop(subscription.identity, None)
        if not matched:
            del self._by_type[subscription.type_id]
