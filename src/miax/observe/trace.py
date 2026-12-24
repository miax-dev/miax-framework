"""Trace context and timed steps (spans) carried in context variables."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
import logging
import re
import secrets
import time
from typing import Any

log = logging.getLogger('miax.trace')

ID_FIELDS = ('request_id', 'conversation_id', 'task_id', 'module')
_TRACEPARENT = re.compile(r'^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$')
_CURRENT = object()


@dataclass(frozen=True)
class TraceContext:
    """Where the current work belongs: its trace, current step and Roscoe ids."""

    trace_id: str
    span_id: str | None = None
    parent_span_id: str | None = None
    link_trace_id: str | None = None
    ids: Mapping[str, str] = field(default_factory=dict)


_current: ContextVar[TraceContext | None] = ContextVar('miax_trace', default=None)
_slow: dict[str, float] = {}


def new_trace_id() -> str:
    return secrets.token_hex(16)


def new_span_id() -> str:
    return secrets.token_hex(8)


def current() -> TraceContext | None:
    """The trace context of the running code, or ``None`` outside any trace."""
    return _current.get()


def fields(context: TraceContext | None = None) -> dict[str, str]:
    """Trace and id fields for a record, without empty values."""
    context = context or _current.get()
    if context is None:
        return {}
    values = {'trace_id': context.trace_id, 'span_id': context.span_id,
              'parent_span_id': context.parent_span_id, 'link_trace_id': context.link_trace_id, **context.ids}
    return {key: value for key, value in values.items() if value}


def _reset(token: Token, previous: TraceContext | None) -> None:
    try:
        _current.reset(token)
    except ValueError:
        # Exited in another context, for example an async generator closed elsewhere.
        _current.set(previous)


@contextmanager
def use(context: TraceContext | None) -> Iterator[TraceContext | None]:
    """Run a block inside a captured trace context (``None`` clears it)."""
    previous = _current.get()
    token = _current.set(context)
    try:
        yield context
    finally:
        _reset(token, previous)


@contextmanager
def bind(**ids: str | None) -> Iterator[TraceContext]:
    """Attach Roscoe ids (request, context, agent, module) to the current trace."""
    unknown = set(ids) - set(ID_FIELDS)
    if unknown:
        raise ValueError(f'Unknown id fields: {", ".join(sorted(unknown))}.')
    previous = _current.get()
    base = previous or TraceContext(new_trace_id())
    context = replace(base, ids={**base.ids, **{key: str(value) for key, value in ids.items() if value}})
    token = _current.set(context)
    try:
        yield context
    finally:
        _reset(token, previous)


def traceparent(context: TraceContext | None = None) -> str | None:
    """The W3C ``traceparent`` header value for a context (default: the current one)."""
    context = context or _current.get()
    if context is None:
        return None
    return f'00-{context.trace_id}-{context.span_id or new_span_id()}-01'


def parse_traceparent(value: str | None) -> TraceContext | None:
    """A remote parent from a W3C ``traceparent`` header, or ``None`` when invalid."""
    match = _TRACEPARENT.match((value or '').strip().lower())
    if not match or match[1] == '0' * 32 or match[2] == '0' * 16:
        return None
    return TraceContext(match[1], span_id=match[2])


def set_slow_thresholds(thresholds: Mapping[str, float]) -> None:
    """Steps that take longer than their threshold in seconds are recorded as warnings."""
    _slow.clear()
    _slow.update({name: float(seconds) for name, seconds in thresholds.items()})


class Span:
    """One timed step. Create it with ``span()``."""

    def __init__(self, name: str, *, level: int, logger: logging.Logger | None, new_trace: bool,
                 link: TraceContext | None, parent: Any, attributes: dict[str, Any]):
        self.name, self.level, self.logger = name, level, logger or log
        self.attributes = {key: value for key, value in attributes.items() if key not in ID_FIELDS}
        self._ids = {key: str(value) for key, value in attributes.items() if key in ID_FIELDS and value}
        self._new_trace, self._link, self._parent = new_trace, link, parent
        self.context: TraceContext | None = None
        self._token: Token | None = None
        self._previous: TraceContext | None = None
        self._start = 0.0
        self._error: dict[str, Any] | None = None
        self.outcome = 'ok'

    def set(self, **attributes: Any) -> None:
        """Add metadata to the record written when the step ends."""
        for key, value in attributes.items():
            if key not in ID_FIELDS:
                self.attributes[key] = value
            elif value:
                self._ids[key] = str(value)
                if self.context is not None:
                    self.context = replace(self.context, ids={**self.context.ids, key: str(value)})
                    _current.set(self.context)

    def fail(self, code: str, error: BaseException | None = None) -> None:
        """Mark a step that returned a failure instead of raising, with the caught exception if any."""
        self.outcome = 'error'
        self.attributes['code'] = code
        if error is not None:
            from .records import error_fields
            self._error = error_fields(error, stack=not isinstance(getattr(error, 'code', None), str))

    def cancel(self) -> None:
        """Mark a step that stopped because it was cancelled."""
        self.outcome = 'cancelled'

    def __enter__(self) -> Span:
        self._previous = _current.get()
        parent = self._previous if self._parent is _CURRENT else self._parent
        link = self._link.trace_id if self._link else None
        if self._new_trace or parent is None:
            self.context = TraceContext(new_trace_id(), new_span_id(), None, link, dict(self._ids))
        else:
            self.context = TraceContext(parent.trace_id, new_span_id(), parent.span_id,
                                        link or parent.link_trace_id, {**parent.ids, **self._ids})
        self._token = _current.set(self.context)
        self._start = time.perf_counter()
        return self

    def __exit__(self, kind, error, traceback) -> None:
        duration = (time.perf_counter() - self._start) * 1000
        level, error_info = self.level, self._error
        if isinstance(error, asyncio.CancelledError):
            self.outcome = 'cancelled'
        elif error is not None:
            from .records import error_fields
            self.outcome = 'error'
            # A typed error with a stable code is an expected outcome: no stack, a warning.
            expected = isinstance(getattr(error, 'code', None), str)
            # An error recorded with fail() is the cause; keep it over the exception that wraps it.
            error_info = error_info or error_fields(error, stack=not expected)
            level = max(level, logging.ERROR if 'stack' in error_info else logging.WARNING)
        if self.outcome == 'error':
            level = max(level, logging.ERROR if error_info and 'stack' in error_info else logging.WARNING)
        if error_info and not self.attributes.get('code') and error_info.get('code'):
            self.attributes['code'] = error_info['code']
        threshold = _slow.get(self.name)
        if threshold is not None and duration > threshold * 1000:
            self.attributes.update(slow=True, slow_threshold_ms=round(threshold * 1000))
            level = max(level, logging.WARNING)
        try:
            if self.logger.isEnabledFor(level):
                self.logger.log(level, '%s %s in %.0f ms', self.name, self.outcome, duration, extra={
                    'event': self.name, 'duration_ms': round(duration, 3),
                    'attributes': {**self.attributes, 'outcome': self.outcome},
                    'trace': self.context, 'error_info': error_info})
        finally:
            if self._token is not None:
                _reset(self._token, self._previous)

    async def __aenter__(self) -> Span:
        return self.__enter__()

    async def __aexit__(self, kind, error, traceback) -> None:
        self.__exit__(kind, error, traceback)


def span(name: str, *, level: int = logging.INFO, logger: logging.Logger | None = None, new_trace: bool = False,
         link: TraceContext | None = None, parent: Any = _CURRENT, **attributes: Any) -> Span:
    """A timed step under the current one, usable with ``with`` and ``async with``.

    ``name`` is the stable event name, for example ``model.call``. One record is
    written when the step ends, with its duration and outcome; an exception is
    recorded and re-raised (with its stack unless it has a string ``code``). ``new_trace`` starts a separate trace and ``link``
    names the trace that caused it; a new trace starts without the ids of its
    parent. ``parent`` replaces the current context, for
    example with one carried by a message; ``None`` starts a new trace. Id
    keywords (``request_id``, ``conversation_id``, ``task_id``, ``module``) become
    ids; others become attributes.
    """
    return Span(name, level=level, logger=logger, new_trace=new_trace, link=link, parent=parent,
                attributes=attributes)
