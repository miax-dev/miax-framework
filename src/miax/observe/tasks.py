"""Background tasks whose unexpected failures are recorded instead of lost."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

from .records import error_fields

log = logging.getLogger('miax.tasks')


def guard_task[T](task: asyncio.Task[T], *, what: str | None = None,
                  logger: logging.Logger | None = None) -> asyncio.Task[T]:
    """Record an unhandled exception from ``task`` when it finishes; cancellation is not a failure."""
    label = what or task.get_name()

    def finished(done: asyncio.Task[T]) -> None:
        if done.cancelled():
            return
        error = done.exception()
        if error is not None:
            (logger or log).error('Background task %s failed: %s', label, type(error).__name__, extra={
                'event': 'task.failed', 'attributes': {'task': label}, 'error_info': error_fields(error)})

    task.add_done_callback(finished)
    return task


def create_task[T](coroutine: Coroutine[Any, Any, T], *, name: str | None = None,
                   logger: logging.Logger | None = None) -> asyncio.Task[T]:
    """``asyncio.create_task`` with ``guard_task`` attached."""
    return guard_task(asyncio.create_task(coroutine, name=name), logger=logger)
