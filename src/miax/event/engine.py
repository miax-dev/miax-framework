"""In-process event delivery onto per-subscription queues.

``publish`` returns when every matching subscription has accepted the event.
It does not call a handler and it does not wait for ``pull``.
"""

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import logging
import math

from miax.identity import Identity, IdentityError, validate_type_id

EVENT_ENGINE = 'miax.event/1'
log = logging.getLogger(__name__)
_LAG = object()


class EventError(Exception):
    """A refused event operation, identified by a stable code.

    Codes: ``invalid_type``, ``unknown_type``, ``conflict``, ``invalid_event``,
    ``cancelled``, ``lagged``, ``closed``.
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
    """One event: type, schema version 1, a JSON payload, and the identity of whoever published it."""

    type_id: str
    payload: object
    origin: Identity
    schema_version: int = 1


def _type_id(type_id: str) -> str:
    try:
        return validate_type_id(type_id)
    except IdentityError as error:
        raise EventError('invalid_type', str(error)) from error


def _require_identity(value: object, role: str) -> Identity:
    if not isinstance(value, Identity):
        raise EventError('invalid_event', f'The {role} must be an Identity.')
    return value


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
    """A subscriber's bounded queue for one exact event type.

    The subscription owns its lifecycle. Once cancelled, lagged or closed it
    receives nothing more, but events already queued can still be pulled.
    """

    def __init__(self, engine: 'EventEngine', type_id: str, subscriber: Identity, queue_size: int):
        self._engine = engine
        self.identity, self.type_id, self.subscriber = Identity.new(), type_id, subscriber
        self._queue_size = queue_size
        self._items: deque[Event | object] = deque()
        self._signal: asyncio.Event | None = None
        self._ended: str | None = None

    @property
    def active(self) -> bool:
        return self._ended is None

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
        """Wait for the next event. Raises once the subscription has ended and its queue is empty."""
        while True:
            event = self.pull()
            if event is not None:
                return event
            if self._ended == 'closed':
                raise EventError('closed', 'The Event Engine is closed.')
            if self._ended is not None:
                raise EventError('cancelled', 'The subscription was cancelled.')
            if self._signal is None:
                self._signal = asyncio.Event()
            self._signal.clear()
            await self._signal.wait()

    def cancel(self) -> None:
        """End this subscription. Cancelling twice is a no-op."""
        self._engine._end(self, 'cancelled')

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

    def _wake(self) -> None:
        if self._signal is not None:
            self._signal.set()


class EventEngine:
    """Match events to subscriptions and leave each copy on that subscription's queue.

    The engine keeps only active subscriptions; ended ones are released.
    """

    def __init__(self, *, queue_size: int = 64):
        self.queue_size = _queue_size(queue_size)
        self._types: dict[str, EventType] = {}
        self._by_type: dict[str, dict[Identity, Subscription]] = {}
        self._watchers: list[Callable[[Event], None]] = []
        self._closed = False

    def watch(self, listener: Callable[[Event], None]) -> Callable[[], None]:
        """Call ``listener`` with every published event of any type, for logging and diagnostics.

        The listener runs during ``publish`` and must return quickly. Its failures are
        logged and never affect delivery. Returns a function that stops watching.
        """
        if not callable(listener):
            raise TypeError('listener must be callable.')
        self._watchers.append(listener)
        return lambda: self._watchers.remove(listener) if listener in self._watchers else None

    def register_type(self, type_id: str, *, registrar: Identity) -> EventType:
        """Register an event type. The same definition may be registered again."""
        self._require_open()
        registration = EventType(_type_id(type_id), _require_identity(registrar, 'registrar'))
        existing = self._types.get(registration.type_id)
        if existing is not None and existing != registration:
            raise EventError('conflict', f'Type {type_id} is already registered with a different definition.')
        self._types[registration.type_id] = registration
        return registration

    def definition(self, type_id: str) -> EventType:
        type_id = _type_id(type_id)
        existing = self._types.get(type_id)
        if existing is None:
            raise EventError('unknown_type', f'Unknown type: {type_id}.')
        return existing

    def subscribe(self, type_id: str, *, subscriber: Identity) -> Subscription:
        """Give the subscriber a new bounded queue for one event type."""
        self._require_open()
        type_id = self._require_event_type(type_id)
        subscription = Subscription(self, type_id, _require_identity(subscriber, 'subscriber'), self.queue_size)
        self._by_type.setdefault(type_id, {})[subscription.identity] = subscription
        return subscription

    def subscriptions(self, type_id: str | None = None) -> tuple[Subscription, ...]:
        """Active subscriptions, optionally for one event type."""
        if type_id is not None:
            return tuple(self._by_type.get(_type_id(type_id), {}).values())
        return tuple(item for matched in self._by_type.values() for item in matched.values())

    def publish(self, event: Event) -> None:
        """Accept the event onto each matching queue and return.

        A full queue clears that subscription only, leaves one lag marker, and
        ends it. Other subscribers still receive the event.
        """
        self._require_open()
        normalized = self._normalize(event)
        for subscription in tuple(self._by_type.get(normalized.type_id, {}).values()):
            if not subscription._offer(normalized):
                subscription._mark_lagged()
                self._end(subscription, 'lagged')
        for watcher in tuple(self._watchers):
            try:
                watcher(Event(normalized.type_id, _copy_payload(normalized.payload), normalized.origin, 1))
            except Exception:
                log.exception('An event watcher failed', extra={'event': 'event.watcher_failed'})

    def close(self) -> None:
        """Stop accepting events and end every open subscription."""
        if self._closed:
            return
        self._closed = True
        self._watchers.clear()
        for subscription in self.subscriptions():
            self._end(subscription, 'closed')

    def _require_open(self) -> None:
        if self._closed:
            raise EventError('closed', 'The Event Engine is closed.')

    def _require_event_type(self, type_id: str) -> str:
        type_id = _type_id(type_id)
        if type_id not in self._types:
            raise EventError('unknown_type', f'Unknown type: {type_id}.')
        return type_id

    def _normalize(self, event: object) -> Event:
        if not isinstance(event, Event):
            raise EventError('invalid_event', 'An event needs a type, schema version 1, a JSON payload, and an origin.')
        type_id = self._require_event_type(event.type_id)
        if type(event.schema_version) is not int or event.schema_version != 1:
            raise EventError('invalid_event', 'Event schema version must be 1.')
        return Event(type_id, _copy_payload(event.payload), _require_identity(event.origin, 'origin'), 1)

    def _end(self, subscription: Subscription, reason: str) -> None:
        if subscription._ended is not None:
            return
        subscription._ended = reason
        matched = self._by_type.get(subscription.type_id)
        if matched is not None:
            matched.pop(subscription.identity, None)
            if not matched:
                del self._by_type[subscription.type_id]
        subscription._wake()
