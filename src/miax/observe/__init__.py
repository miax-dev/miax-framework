"""Observability: trace context, timed steps, the shared record format and task guards.

The framework produces records through standard ``logging``; it never
configures handlers or levels. The host (for example Roscoe Core) decides where
records go, using ``JsonFormatter`` and ``ContextFilter``. See
``docs/observability.md`` and ``docs/contracts/observe-record-v1.md``.
"""

from .content import content, content_enabled, enable_content
from .records import FORMAT_VERSION, REDACTED, ContextFilter, JsonFormatter, error_fields, record_fields, redact
from .tasks import create_task, guard_task
from .trace import (ID_FIELDS, Span, TraceContext, bind, current, fields, new_span_id, new_trace_id,
                    parse_traceparent, set_slow_thresholds, span, traceparent, use)

__all__ = [
    'FORMAT_VERSION', 'ID_FIELDS', 'REDACTED', 'ContextFilter', 'JsonFormatter', 'Span', 'TraceContext', 'bind',
    'content', 'content_enabled', 'create_task', 'current', 'enable_content', 'error_fields', 'fields',
    'guard_task', 'new_span_id', 'new_trace_id', 'parse_traceparent', 'record_fields', 'redact',
    'set_slow_thresholds', 'span', 'traceparent', 'use',
]
