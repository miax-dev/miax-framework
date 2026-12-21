"""Opt-in content debug: prompts, replies and tool data, kept apart from ordinary records.

Content is off unless the host switches it on. Records go to the ``miax.content``
logger, which does not propagate, so they reach only a handler the host
attaches for content.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger('miax.content')
log.propagate = False
_enabled = False


def enable_content(enabled: bool) -> None:
    """Switch content records on or off. Only the host calls this."""
    global _enabled
    _enabled = bool(enabled)


def content_enabled() -> bool:
    return _enabled


def content(event: str, **payload: Any) -> None:
    """Record content under the current trace when content debug is on."""
    if _enabled:
        log.debug('%s', event, extra={'event': event, 'attributes': payload})
