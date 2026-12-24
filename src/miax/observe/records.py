"""The shared record format: one JSON object per line, with redaction."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import json
import logging
import re
import traceback
from typing import Any

from .trace import TraceContext, current, fields

FORMAT_VERSION = 1
_LEVELS = {logging.DEBUG: 'debug', logging.INFO: 'info', logging.WARNING: 'warning', logging.ERROR: 'error'}
_ORDER = ('time', 'level', 'component', 'logger', 'event', 'message', 'trace_id', 'span_id', 'parent_span_id',
          'link_trace_id', 'request_id', 'conversation_id', 'task_id', 'module', 'duration_ms', 'error', 'attributes')
REDACTED = '[redacted]'
_SECRET_KEY = re.compile(r'^(.*[_\-])?(pass(word|wd|phrase)?|secret|token|api[_\-]?key|authorization|credentials?'
                         r'|private[_\-]?key|cookie|session[_\-]?key)$', re.IGNORECASE)
_PATTERNS = (
    re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(-----END [A-Z ]*PRIVATE KEY-----|$)', re.DOTALL),
    re.compile(r'\b(sk|rk|pk)-[A-Za-z0-9_\-]{16,}'),
    re.compile(r'\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}'),
    re.compile(r'\bgithub_pat_[A-Za-z0-9_]{20,}'),
    re.compile(r'\bxox[abprs]-[A-Za-z0-9-]{10,}'),
    re.compile(r'\bAKIA[0-9A-Z]{16}\b'),
    re.compile(r'\bAIza[0-9A-Za-z_\-]{35}\b'),
    re.compile(r'\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}'),
    # A credential, not a word: it has a digit or a symbol, as tokens and base64 do.
    re.compile(r'(?i)\b(bearer|basic)\s+(?=[A-Za-z0-9._~+/=\-]*[0-9._~+/=\-])[A-Za-z0-9._~+/=\-]{12,}'),
)
# The prefix is bounded so long hyphenated text cannot make matching quadratic.
_ASSIGNMENT = re.compile(r'(?i)\b([A-Za-z_\-]{0,40}(?:password|passwd|secret|token|api[_-]?key|apikey))(\s*[=:]\s*)'
                         r'("[^"]*"|\'[^\']*\'|[^\s,;&]+)')


def redact(value: Any, *, _depth: int = 0) -> Any:
    """Replace likely secrets in text, and values under secret-looking keys."""
    if isinstance(value, str):
        for pattern in _PATTERNS:
            value = pattern.sub(REDACTED, value)
        return _ASSIGNMENT.sub(lambda match: f'{match[1]}{match[2]}{REDACTED}', value)
    if _depth > 8:
        return value
    if isinstance(value, Mapping):
        return {str(key): REDACTED if isinstance(key, str) and _SECRET_KEY.search(key) and item not in (None, '')
                else redact(item, _depth=_depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item, _depth=_depth + 1) for item in value]
    return value


def error_fields(error: BaseException, *, stack: bool = True) -> dict[str, Any]:
    """The ``error`` field of a record: type, stable code when known, message and stack."""
    code = getattr(error, 'code', None)
    result: dict[str, Any] = {'type': type(error).__name__, 'message': str(error)}
    if isinstance(code, str) and code:
        result['code'] = code
    if stack and error.__traceback__ is not None:
        result['stack'] = ''.join(traceback.format_exception(type(error), error, error.__traceback__))
    return result


class ContextFilter(logging.Filter):
    """Capture the trace context when a record is created, before a queue moves it to another thread."""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, 'trace', None) is None:
            record.trace = current()
        return True


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        if isinstance(value, Mapping):
            return {str(key): _json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [_json_safe(item) for item in value]
        return str(value)


def record_fields(record: logging.LogRecord, component: str) -> dict[str, Any]:
    """The record format as a dictionary (see ``docs/contracts/observe-record-v1.md``)."""
    trace = getattr(record, 'trace', None)
    context = trace if isinstance(trace, TraceContext) else current()
    level = _LEVELS.get(record.levelno, 'error' if record.levelno > logging.ERROR else 'debug')
    stamp = datetime.fromtimestamp(record.created, UTC)
    values: dict[str, Any] = {
        'time': stamp.strftime('%Y-%m-%dT%H:%M:%S.') + f'{stamp.microsecond // 1000:03d}Z',
        'level': level, 'component': component, 'logger': record.name,
        'event': getattr(record, 'event', None) or 'log', 'message': record.getMessage(),
        **fields(context),
    }
    duration = getattr(record, 'duration_ms', None)
    if isinstance(duration, (int, float)):
        values['duration_ms'] = duration
    error = getattr(record, 'error_info', None)
    if error is None and record.exc_info and record.exc_info[1] is not None:
        error = error_fields(record.exc_info[1])
    if error:
        values['error'] = error
    attributes = getattr(record, 'attributes', None)
    if isinstance(attributes, Mapping) and attributes:
        values['attributes'] = _json_safe(dict(attributes))
    values = redact(values)
    return {key: values[key] for key in _ORDER if key in values}


class JsonFormatter(logging.Formatter):
    """Format records as single JSON lines in the shared record format."""

    def __init__(self, component: str):
        super().__init__()
        self.component = component

    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(record_fields(record, self.component), ensure_ascii=False, separators=(',', ':'))
