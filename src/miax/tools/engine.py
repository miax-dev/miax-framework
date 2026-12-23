"""MIAX Tool Engine: discovery and execution across tool providers.

The engine registers tools and runs them. ``converse`` runs the tool loop for a
model the caller supplies (see ``miax.tools.loop``); the caller owns the
conversation and decides which tools are offered.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
import inspect
import json
import logging
import math
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from miax.identity import Identity
from miax.observe import Span, content, content_enabled, span

if TYPE_CHECKING:
    from miax.neural.text.messages import Message
    from .loop import LoopEvent, Model, OfferedTools, ToolOffer

log = logging.getLogger(__name__)

TOOL_ENGINE = 'miax.tools/1'
TOOL_PROVIDER = 'miax.tools.provider/1'
MAX_RESULT = 16000

_NAME = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
_TYPES = frozenset({'string', 'number', 'integer', 'boolean', 'array', 'object'})
_KEYWORDS = frozenset({
    'type', 'properties', 'required', 'enum', 'additionalProperties', 'items',
    'minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum',
})
_BOUNDS = ('minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum')
_ANNOTATIONS = frozenset({'description', 'title', 'default', 'examples', '$comment', 'deprecated'})
_RESULT_CODES = frozenset({
    'ok', 'unknown_tool', 'ambiguous_tool', 'invalid_arguments', 'denied', 'changed', 'timed_out', 'failed',
    'unavailable'})
_TYPE_LABEL = {
    'string': 'a string', 'number': 'a number', 'integer': 'an integer',
    'boolean': 'a boolean', 'array': 'an array', 'object': 'an object',
}
_INVALID = object()
ResultCode = Literal['ok', 'unknown_tool', 'ambiguous_tool', 'invalid_arguments', 'denied', 'changed',
                     'timed_out', 'failed', 'unavailable']
RefusalCode = Literal['invalid_name', 'invalid_schema']


class ToolError(Exception):
    """A refused engine operation, identified by a stable code.

    Codes are ``invalid_provider``, ``conflict``, ``unknown_provider`` and
    ``failed``. A definition the engine will not register is a
    :class:`ToolRefusal`, not a raised error.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ToolHints:
    """Annotations stored with a tool. The engine does not treat them as permission."""

    read_only: bool = False
    destructive: bool = False
    idempotent: bool = False
    open_world: bool = False


@dataclass(frozen=True)
class ToolDefinition:
    """A provider's declaration of one executable tool."""

    name: str
    description: str
    parameters: Mapping[str, Any] = field(default_factory=lambda: {'type': 'object', 'properties': {}})
    output: Mapping[str, Any] | None = None
    hints: ToolHints = field(default_factory=ToolHints)

    def __post_init__(self):
        if not isinstance(self.description, str):
            raise ValueError('Tool description must be a string.')
        if not isinstance(self.parameters, Mapping) or isinstance(self.parameters, (str, bytes)):
            raise ValueError('Tool parameters must be a mapping.')
        if self.output is not None and (not isinstance(self.output, Mapping) or isinstance(self.output, (str, bytes))):
            raise ValueError('Tool output schema must be a mapping.')
        if not isinstance(self.hints, ToolHints):
            raise ValueError('Tool hints must be ToolHints.')
        for name in ('read_only', 'destructive', 'idempotent', 'open_world'):
            if type(getattr(self.hints, name)) is not bool:
                raise ValueError(f'Tool hint {name} must be a boolean.')


@dataclass(frozen=True)
class ToolResult:
    """The outcome of one attempt. Ordinary failures stay results and are not raised.

    ``identity`` is the call; ``tool`` is the registered tool that was found.
    """

    content: str
    is_error: bool = False
    code: ResultCode = 'ok'
    identity: Identity | None = None
    tool: Identity | None = None

    def __post_init__(self):
        if self.code not in _RESULT_CODES:
            raise ValueError(f'Unknown tool result code: {self.code!r}.')
        if not isinstance(self.content, str):
            raise ValueError('Tool result content must be a string.')
        for name in ('identity', 'tool'):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Identity):
                raise TypeError(f'Tool result {name} must be an Identity.')
        # ToolResult(message, True) remains a failure when the caller omits a code.
        if self.is_error and self.code == 'ok':
            object.__setattr__(self, 'code', 'failed')
        elif self.code != 'ok':
            object.__setattr__(self, 'is_error', True)
        else:
            object.__setattr__(self, 'is_error', False)


@dataclass(frozen=True)
class ToolInput:
    """One host-supplied input associated with an invocation."""

    role: str
    sender: str
    content: str = field(repr=False)
    request_id: str | None = None
    interface: str | None = None
    device: str | None = None


@dataclass(frozen=True)
class ToolInvocationContext:
    """In-process caller information supplied by the host, not by the model."""

    task_id: str | None = None
    conversation_id: str | None = None
    request_id: str | None = None
    inputs: tuple[ToolInput, ...] = ()
    scope: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, 'inputs', tuple(self.inputs))
        object.__setattr__(self, 'scope', MappingProxyType(dict(self.scope)))


@dataclass(frozen=True)
class ToolRefusal:
    """One definition the engine did not register."""

    provider_id: str
    name: str
    code: RefusalCode
    message: str


@dataclass(frozen=True)
class ProviderFailure:
    """A provider whose latest registration or refresh failed."""

    provider: object
    provider_id: str | None
    code: str
    message: str


class RegisteredTool:
    """A registered definition and the identity given to it.

    The stored schemas cannot be changed from outside: ``definition`` and the
    schema properties return fresh copies. A changed definition gets a new
    identity.
    """

    __slots__ = ('_identity', '_provider_id', '_name', '_description', '_hints', '_parameters', '_output')

    def __init__(self, identity: Identity, provider_id: str, name: str, description: str,
                 parameters: str, output: str | None, hints: ToolHints):
        for key, value in (('_identity', identity), ('_provider_id', provider_id), ('_name', name),
                           ('_description', description), ('_hints', hints), ('_parameters', parameters),
                           ('_output', output)):
            object.__setattr__(self, key, value)

    def __setattr__(self, name, value):
        raise AttributeError('RegisteredTool is immutable.')

    identity = property(lambda self: self._identity)
    provider_id = property(lambda self: self._provider_id)
    name = property(lambda self: self._name)
    description = property(lambda self: self._description)
    hints = property(lambda self: self._hints)

    @property
    def parameters(self) -> dict[str, Any]:
        """A copy of the input schema."""
        return json.loads(self._parameters)

    @property
    def output(self) -> dict[str, Any] | None:
        """A copy of the advertised output schema. The engine does not enforce it."""
        return None if self._output is None else json.loads(self._output)

    @property
    def definition(self) -> ToolDefinition:
        """A fresh copy of the registered definition."""
        return ToolDefinition(self._name, self._description, self.parameters, self.output, self._hints)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RegisteredTool) and all(
            getattr(self, key) == getattr(other, key) for key in self.__slots__)

    def __hash__(self) -> int:
        return hash(self._identity)

    def __repr__(self) -> str:
        return f'RegisteredTool({self._provider_id!r}, {self._name!r}, {self._identity!r})'


ToolGate = Callable[[RegisteredTool, Mapping[str, Any], Identity], bool | Awaitable[bool]]
ContextToolGate = Callable[
    [RegisteredTool, Mapping[str, Any], Identity, ToolInvocationContext | None], bool | Awaitable[bool]]


class SchemaValidator(Protocol):
    """Checks tool schemas at registration and arguments before a call.

    ``check_schema`` returns why a schema cannot be registered, or None.
    ``errors`` returns argument problems; an empty list means valid. A
    validator must refuse any keyword it does not enforce.
    """

    def check_schema(self, schema: Mapping[str, Any]) -> str | None: ...
    def errors(self, schema: Mapping[str, Any], value: object) -> list[str]: ...


class ToolProvider(Protocol):
    """Native tools, a later MCP adapter, or any other mechanism can implement this."""

    id: str

    def tools(self) -> Sequence[ToolDefinition]: ...
    async def invoke(self, name: str, arguments: Mapping[str, Any]) -> ToolResult | str | Any: ...


@runtime_checkable
class ContextualToolProvider(Protocol):
    """Optional provider extension for tools that need host-supplied caller context."""

    async def invoke_with_context(self, name: str, arguments: Mapping[str, Any],
                                  context: ToolInvocationContext | None) -> ToolResult | str | Any: ...


class NativeTools:
    """A tool provider backed by Python functions taking keyword arguments."""

    def __init__(self, id: str, *, guidance: str = ''):
        if not isinstance(guidance, str):
            raise TypeError('Tool guidance must be text.')
        self.id = id
        self.guidance = guidance
        self._tools: dict[str, tuple[ToolDefinition, Callable[..., Any | Awaitable[Any]]]] = {}

    def add(self, definition: ToolDefinition, function: Callable[..., Any | Awaitable[Any]]):
        if not isinstance(definition.name, str) or not _NAME.match(definition.name):
            raise ValueError(f'Invalid tool name: {definition.name!r}')
        self._tools[definition.name] = (definition, function)

    def tool(self, name: str, description: str, parameters: Mapping[str, Any] | None = None, *,
             output: Mapping[str, Any] | None = None, hints: ToolHints | None = None):
        """Decorator form of :meth:`add`."""
        def register(function):
            definition = ToolDefinition(
                name, description,
                {'type': 'object', 'properties': {}} if parameters is None else parameters,
                output, hints or ToolHints())
            self.add(definition, function)
            return function
        return register

    def tools(self) -> Sequence[ToolDefinition]:
        return tuple(definition for definition, _ in self._tools.values())

    async def invoke(self, name: str, arguments: Mapping[str, Any]):
        _, function = self._tools[name]
        result = function(**arguments)
        return await result if inspect.isawaitable(result) else result


def _json_copy(value: object) -> object:
    """A detached JSON copy, or ``_INVALID`` when the value is not JSON."""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError, RecursionError):
        return _INVALID


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def _matches_type(expected: str, value: object) -> bool:
    if expected == 'string':
        return isinstance(value, str)
    if expected == 'boolean':
        return isinstance(value, bool)
    if expected == 'integer':
        return type(value) is int
    if expected == 'number':
        return type(value) in (int, float)
    if expected == 'array':
        return isinstance(value, list)
    if expected == 'object':
        return isinstance(value, dict)
    return False


def _enum_equal(value: object, item: object) -> bool:
    if isinstance(value, bool) or isinstance(item, bool):
        return isinstance(value, bool) and isinstance(item, bool) and value == item
    if type(value) in (int, float) and type(item) in (int, float):
        return value == item
    return value == item


class BasicSchemaValidator:
    """A small JSON Schema subset, enforced completely.

    Accepted keywords are ``type`` (one of string, number, integer, boolean,
    array, object), ``properties``, ``required``, ``enum``, boolean
    ``additionalProperties``, ``items`` and numeric bounds, plus the annotations
    ``description``, ``title``, ``default``, ``examples``, ``$comment`` and
    ``deprecated``. Any other keyword is refused rather than ignored. The root
    must be an object schema.
    """

    def check_schema(self, schema: Mapping[str, Any]) -> str | None:
        return self._check(schema, root=True)

    def errors(self, schema: Mapping[str, Any], value: object) -> list[str]:
        return self._errors(schema, value, '')

    def _check(self, schema: object, *, root: bool) -> str | None:
        if not isinstance(schema, dict):
            return 'A schema must be an object.'
        for key in schema:
            if key not in _KEYWORDS and key not in _ANNOTATIONS:
                return f'Schema keyword {key} is not accepted.'
        schema_type = schema.get('type')
        if root:
            if schema_type != 'object':
                return 'A tool schema must be an object schema.'
        elif schema_type not in _TYPES:
            return f'Schema type {schema_type!r} is not accepted.'
        if 'additionalProperties' in schema and type(schema['additionalProperties']) is not bool:
            return 'additionalProperties must be a boolean.'
        if schema_type != 'object' and any(key in schema for key in ('properties', 'required', 'additionalProperties')):
            return 'properties, required and additionalProperties apply only to object schemas.'
        if 'items' in schema and schema_type != 'array':
            return 'items applies only to array schemas.'
        for key in _BOUNDS:
            if key not in schema:
                continue
            if schema_type not in ('integer', 'number'):
                return f'{key} applies only to numeric schemas.'
            bound = schema[key]
            if not (type(bound) is int or (type(bound) is float and math.isfinite(bound))):
                return f'{key} must be a finite number.'
        required = schema.get('required')
        if required is not None and (
                not isinstance(required, list) or any(not isinstance(item, str) or not item for item in required)):
            return 'required must be a list of strings.'
        enum = schema.get('enum')
        if enum is not None:
            if not isinstance(enum, list) or not enum:
                return 'enum must be a non-empty list.'
            if any(not _matches_type(schema_type, item) for item in enum):
                return 'enum values must match the schema type.'
        properties = schema.get('properties')
        if properties is not None:
            if not isinstance(properties, dict):
                return 'properties must be an object.'
            for name, child in properties.items():
                if not isinstance(name, str) or not name:
                    return 'property names must be strings.'
                problem = self._check(child, root=False)
                if problem:
                    return problem
        if 'items' in schema:
            return self._check(schema['items'], root=False)
        return None

    def _errors(self, schema: Mapping[str, Any], value: object, path: str) -> list[str]:
        expected = schema.get('type')
        if isinstance(expected, str) and not _matches_type(expected, value):
            return [f'{path or "arguments"} must be {_TYPE_LABEL.get(expected, expected)}.']
        messages: list[str] = []
        enum = schema.get('enum')
        if isinstance(enum, list) and not any(_enum_equal(value, item) for item in enum):
            shown = ', '.join(json.dumps(item, ensure_ascii=False) for item in enum)
            messages.append(f'{path or "value"} must be one of: {shown}.')
        if expected == 'object' and isinstance(value, dict):
            properties = schema.get('properties') or {}
            if schema.get('additionalProperties', True) is False:
                unexpected = [f'{path}.{key}' if path else str(key) for key in value if key not in properties]
                if unexpected:
                    messages.append('Unexpected arguments: ' + ', '.join(unexpected) + '.')
            missing = [f'{path}.{name}' if path else name for name in schema.get('required') or () if name not in value]
            if missing:
                messages.append('Missing required arguments: ' + ', '.join(missing) + '.')
            for key, child in properties.items():
                if key in value:
                    messages.extend(self._errors(child, value[key], f'{path}.{key}' if path else key))
        if expected == 'array' and isinstance(value, list) and isinstance(schema.get('items'), dict):
            for index, item in enumerate(value):
                messages.extend(self._errors(schema['items'], item, f'{path}[{index}]'))
        if expected in ('integer', 'number') and type(value) in (int, float):
            for key, invalid, description in (
                    ('minimum', lambda limit: value < limit, 'at least'),
                    ('maximum', lambda limit: value > limit, 'at most'),
                    ('exclusiveMinimum', lambda limit: value <= limit, 'greater than'),
                    ('exclusiveMaximum', lambda limit: value >= limit, 'less than')):
                if key in schema and invalid(schema[key]):
                    messages.append(f'{path or "value"} must be {description} {schema[key]}.')
        return messages


def _text(value: object) -> str:
    if isinstance(value, ToolResult):
        return value.content
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


@dataclass(frozen=True)
class _LiveTool:
    tool: RegisteredTool
    provider: ToolProvider
    parameters: dict[str, Any]
    signature: str


_Key = tuple[str, str]


class ToolEngine:
    """Register tools per provider and execute one named tool at a time.

    Tools are keyed by provider id and name, so two providers may offer the
    same name; ``invoke`` then needs ``provider=`` to choose.
    """

    def __init__(self, *, timeout: float = 30, max_result: int = MAX_RESULT,
                 validator: SchemaValidator | None = None, shutdown_timeout: float = 30,
                 cancellation_timeout: float = 5):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError('timeout must be a positive number of seconds.')
        if isinstance(max_result, bool) or not isinstance(max_result, int) or max_result < 1:
            raise ValueError('max_result must be a positive integer.')
        for name, value in (('shutdown_timeout', shutdown_timeout), ('cancellation_timeout', cancellation_timeout)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number of seconds.')
        self.timeout = float(timeout)
        self.max_result = max_result
        self.shutdown_timeout = float(shutdown_timeout)
        self.cancellation_timeout = float(cancellation_timeout)
        self.validator: SchemaValidator = validator or BasicSchemaValidator()
        self.gate: ToolGate | None = None
        self.context_gate: ContextToolGate | None = None
        self._providers: dict[str, ToolProvider] = {}
        self._tools: dict[_Key, _LiveTool] = {}
        self._refusals: dict[str, tuple[ToolRefusal, ...]] = {}
        self._provider_failures: list[ProviderFailure] = []
        self._accepting = True
        self._active: set[asyncio.Task] = set()

    def add_provider(self, provider: ToolProvider) -> tuple[ToolRefusal, ...]:
        """Register a provider and read its tools. Adding the same provider refreshes it.

        A different provider with the same id raises ``ToolError('conflict')``.
        """
        provider_id = getattr(provider, 'id', None)
        if not isinstance(provider_id, str) or not provider_id:
            error = ToolError('invalid_provider', 'A tool provider needs a non-empty string id.')
            self._record_provider_failure(provider, error)
            raise error
        existing = self._providers.get(provider_id)
        if existing is not None and existing is not provider:
            error = ToolError('conflict', f'Another tool provider already uses the id {provider_id}.')
            self._record_provider_failure(provider, error)
            raise error
        if not isinstance(getattr(provider, 'guidance', ''), str):
            error = ToolError('invalid_provider', 'Optional tool guidance must be text.')
            self._record_provider_failure(provider, error)
            raise error
        self._providers[provider_id] = provider
        return self.refresh(provider)

    def refresh(self, provider: ToolProvider) -> tuple[ToolRefusal, ...]:
        """Re-read one provider.

        New names are added and removed names are dropped. A changed definition
        gets a new identity; the same definition keeps its identity.
        """
        provider_id = self._provider_id(provider)
        try:
            listed = tuple(provider.tools())
        except Exception as error:
            log.exception('Tool provider %s could not list tools', provider_id,
                          extra={'event': 'tool.provider_failed', 'attributes': {'provider': provider_id}})
            self._tools = {key: live for key, live in self._tools.items() if key[0] != provider_id}
            self._refusals.pop(provider_id, None)
            failure = ToolError('failed', f'Tool provider {provider_id} could not list tools: {error}')
            self._record_provider_failure(provider, failure)
            raise failure from error
        refusals: list[ToolRefusal] = []
        accepted: dict[str, tuple[ToolDefinition, dict[str, Any], str | None, str]] = {}
        for item in listed:
            prepared = self._prepare(provider_id, item)
            if isinstance(prepared, ToolRefusal):
                refusals.append(prepared)
                continue
            accepted.pop(prepared[0].name, None)
            accepted[prepared[0].name] = prepared
        for refusal in refusals:
            log.error('Refused tool %r from %s (%s): %s', refusal.name, refusal.provider_id, refusal.code, refusal.message,
                      extra={'event': 'tool.refused', 'attributes': {'provider': refusal.provider_id,
                                                                     'tool': refusal.name, 'code': refusal.code}})
        updated: dict[_Key, _LiveTool] = {}
        for name, (definition, parameters, output, signature) in accepted.items():
            key = (provider_id, name)
            live = self._tools.get(key)
            if live is None or live.signature != signature:
                tool = RegisteredTool(Identity.new(), provider_id, name, definition.description,
                                      _canonical(parameters), output, definition.hints)
                live = _LiveTool(tool, provider, parameters, signature)
            updated[key] = live
        # Existing tools keep their position; new ones are appended in listing order.
        tools = {key: updated.pop(key) if key[0] == provider_id else live
                 for key, live in self._tools.items() if key[0] != provider_id or key in updated}
        tools.update(updated)
        self._tools = tools
        self._refusals[provider_id] = tuple(refusals)
        self._clear_provider_failure(provider)
        return tuple(refusals)

    def remove_provider(self, provider: ToolProvider) -> None:
        """Drop a provider and the tools it registered."""
        self._clear_provider_failure(provider)
        provider_id = getattr(provider, 'id', None)
        if self._providers.get(provider_id) is not provider:
            return
        del self._providers[provider_id]
        self._refusals.pop(provider_id, None)
        self._tools = {key: live for key, live in self._tools.items() if key[0] != provider_id}

    @property
    def providers(self) -> tuple[ToolProvider, ...]:
        return tuple(self._providers.values())

    @property
    def refusals(self) -> tuple[ToolRefusal, ...]:
        """Definitions refused by the latest refresh of each provider."""
        return tuple(refusal for refusals in self._refusals.values() for refusal in refusals)

    @property
    def provider_failures(self) -> tuple[ProviderFailure, ...]:
        """Latest provider registration or listing failures, until retried or removed."""
        return tuple(self._provider_failures)

    def _record_provider_failure(self, provider: object, error: ToolError) -> None:
        self._clear_provider_failure(provider)
        provider_id = getattr(provider, 'id', None)
        self._provider_failures.append(ProviderFailure(
            provider, provider_id if isinstance(provider_id, str) else None, error.code, str(error)))

    def _clear_provider_failure(self, provider: object) -> None:
        self._provider_failures = [item for item in self._provider_failures if item.provider is not provider]

    def specs(self) -> tuple[RegisteredTool, ...]:
        """Registered tools by provider, then listing order. This does not ask providers again."""
        return tuple(live.tool for live in self._tools.values())

    def guidance(self, providers: Sequence[str]) -> str:
        """Instructions only for providers whose tools the caller actually offers."""
        sections = []
        for identifier in dict.fromkeys(providers):
            provider = self._providers.get(identifier)
            text = getattr(provider, 'guidance', '')
            if not isinstance(text, str):
                raise ToolError('invalid_provider', 'Optional tool guidance must be text.')
            if text.strip():
                sections.append(f'Tool guidance ({identifier}):\n{text.strip()}')
        return '\n\n'.join(sections)

    def offer(self, offer: 'ToolOffer | None' = None) -> 'OfferedTools':
        """The tools ``offer`` selects, named for a model, with their providers' guidance."""
        from .loop import ToolOffer, offer_tools
        return offer_tools(self, offer or ToolOffer())

    def converse(self, model: 'Model', messages: Sequence['Message'], *, offer: 'ToolOffer | None' = None,
                 context: ToolInvocationContext | None = None, max_steps: int = 24,
                 on_limit: Callable[[int], Awaitable[bool]] | None = None) -> AsyncIterator['LoopEvent']:
        """Run the tool loop: the model answers and every tool it calls runs, until it replies.

        After ``max_steps`` model calls the loop asks ``on_limit``; without it, or
        when it answers no, the loop finishes with ``stopped``.
        """
        from .loop import ToolOffer, converse
        return converse(self, model, messages, offer=offer or ToolOffer(), context=context,
                        max_steps=max_steps, on_limit=on_limit)

    async def invoke(self, name: str, arguments: Mapping[str, Any], *, provider: str | None = None,
                     context: ToolInvocationContext | None = None) -> ToolResult:
        """Run one named tool. Ordinary failures are results and are not raised.

        Arguments are copied once on entry; the gate and the provider each get
        their own copy of the checked value. If the registration changes while
        the gate decides, the call is not run and the result code is ``changed``.
        """
        if not self._accepting:
            return ToolResult('The Tool Engine is stopping or stopped.', code='unavailable')
        if context is not None and not isinstance(context, ToolInvocationContext):
            raise TypeError('context must be a ToolInvocationContext or None.')
        snapshot = _json_copy(arguments) if isinstance(arguments, Mapping) else _INVALID
        task = asyncio.create_task(self._invoke(name, snapshot, provider=provider, context=context))
        self._active.add(task)
        task.add_done_callback(self._active.discard)
        try:
            return await task
        finally:
            if task.done():
                self._active.discard(task)

    async def aclose(self) -> None:
        """Drain calls, cancel overdue work, and report unresponsive cancellation."""
        if asyncio.current_task() in self._active:
            raise ToolError('busy', 'A tool invocation cannot wait for itself to finish.')
        self._accepting = False
        active = {task for task in self._active if not task.done()}
        if not active:
            return
        _, pending = await asyncio.wait(active, timeout=self.shutdown_timeout)
        for task in pending:
            task.cancel()
        if pending:
            _, pending = await asyncio.wait(pending, timeout=self.cancellation_timeout)
        if pending:
            raise ToolError('shutdown_timeout', f'{len(pending)} tool call(s) did not stop after cancellation.')

    def open(self) -> None:
        """Allow calls again after a completed shutdown."""
        if self._active:
            raise ToolError('busy', 'Cannot open the Tool Engine while calls are draining.')
        self._accepting = True

    async def _invoke(self, name: str, snapshot: object, *, provider: str | None,
                      context: ToolInvocationContext | None) -> ToolResult:
        ids = {} if context is None else {'task_id': context.task_id, 'conversation_id': context.conversation_id,
                                          'request_id': context.request_id}
        with span('tool.call', logger=log, tool=name, provider=provider, **ids) as step:
            if content_enabled():
                content('tool.arguments', tool=name, arguments=None if snapshot is _INVALID else snapshot)
            result = await self._run_tool(name, snapshot, provider=provider, context=context, step=step)
            step.set(provider=step.attributes.get('provider') or provider, result_chars=len(result.content))
            if result.code != 'ok' and step.outcome == 'ok':
                step.fail(result.code)
            if content_enabled():
                content('tool.result', tool=name, code=result.code, content=result.content)
            return result

    async def _run_tool(self, name: str, snapshot: object, *, provider: str | None,
                        context: ToolInvocationContext | None, step: Span) -> ToolResult:
        matches = [live for (owner, tool_name), live in self._tools.items()
                   if tool_name == name and (provider is None or owner == provider)]
        if not matches:
            return ToolResult(f'Unknown tool: {name}.', code='unknown_tool')
        if len(matches) > 1:
            owners = ', '.join(live.tool.provider_id for live in matches)
            return ToolResult(f'The tool {name} is offered by {owners}; choose a provider.', code='ambiguous_tool')
        live = matches[0]
        step.set(provider=live.tool.provider_id)
        key = (live.tool.provider_id, live.tool.name)
        call = Identity.new()
        tool = live.tool.identity
        if not isinstance(snapshot, dict):
            return self._result('Arguments must be a JSON object.', 'invalid_arguments', call, tool)
        errors = self.validator.errors(live.parameters, snapshot)
        if errors:
            return self._result(' '.join(errors), 'invalid_arguments', call, tool)
        gate, context_gate = self.gate, self.context_gate
        try:
            if gate is not None:
                decision = gate(live.tool, _json_copy(snapshot), call)
                if inspect.isawaitable(decision):
                    decision = await decision
                if decision is not True:
                    return self._result(f'The tool {name} was denied.', 'denied', call, tool)
                if self._tools.get(key) is not live:
                    return self._result(f'The tool {name} changed before it ran.', 'changed', call, tool)
            if context_gate is not None:
                decision = context_gate(live.tool, _json_copy(snapshot), call, context)
                if inspect.isawaitable(decision):
                    decision = await decision
                if decision is not True:
                    return self._result(f'The tool {name} was denied.', 'denied', call, tool)
                if self._tools.get(key) is not live:
                    return self._result(f'The tool {name} changed before it ran.', 'changed', call, tool)
        except Exception as error:  # noqa: BLE001 - the attempt still finishes as a result
            step.fail('failed', error)
            return self._result(f'The tool {name} failed: {error}', 'failed', call, tool)
        try:
            async with asyncio.timeout(self.timeout):
                if isinstance(live.provider, ContextualToolProvider):
                    value = await live.provider.invoke_with_context(name, _json_copy(snapshot), context)
                else:
                    value = await live.provider.invoke(name, _json_copy(snapshot))
        except TimeoutError:
            return self._result(f'The tool {name} did not finish in time.', 'timed_out', call, tool)
        except Exception as error:  # noqa: BLE001 - reported to the caller, not raised
            step.fail('failed', error)
            return self._result(f'The tool {name} failed: {error}', 'failed', call, tool)
        code: ResultCode = value.code if isinstance(value, ToolResult) else 'ok'
        return self._result(_text(value), code, call, tool)

    def _provider_id(self, provider: ToolProvider) -> str:
        provider_id = getattr(provider, 'id', None)
        if not isinstance(provider_id, str) or self._providers.get(provider_id) is not provider:
            raise ToolError('unknown_provider', 'Add the provider before refreshing it.')
        return provider_id

    def _prepare(self, provider_id: str, item: object
                 ) -> tuple[ToolDefinition, dict[str, Any], str | None, str] | ToolRefusal:
        if not isinstance(item, ToolDefinition):
            return ToolRefusal(provider_id, '', 'invalid_name', 'A tool definition must be a ToolDefinition.')
        if not isinstance(item.name, str) or not _NAME.match(item.name):
            shown = item.name if isinstance(item.name, str) else ''
            return ToolRefusal(provider_id, shown, 'invalid_name', f'Invalid tool name: {item.name!r}.')
        parameters = _json_copy(item.parameters)
        output = None if item.output is None else _json_copy(item.output)
        if parameters is _INVALID or output is _INVALID:
            return ToolRefusal(provider_id, item.name, 'invalid_schema', 'Schema values must be JSON.')
        for schema in (parameters, output):
            if schema is None:
                continue
            try:
                problem = self.validator.check_schema(schema)
            except Exception as error:  # noqa: BLE001 - a validator failure refuses the tool
                problem = f'The schema validator failed: {error}'
            if problem:
                return ToolRefusal(provider_id, item.name, 'invalid_schema', problem)
        hints = item.hints
        signature = _canonical({
            'description': item.description, 'parameters': parameters, 'output': output,
            'hints': [hints.read_only, hints.destructive, hints.idempotent, hints.open_world],
        })
        return item, parameters, None if output is None else _canonical(output), signature

    def _result(self, content: str, code: ResultCode, call: Identity, tool: Identity) -> ToolResult:
        if len(content) > self.max_result:
            content = content[:self.max_result] + '\n[Result truncated.]'
        return ToolResult(content, code=code, identity=call, tool=tool)
