"""MIAX Tool Engine: discovery and execution across tool providers.

The engine registers a named tool and runs it. The host decides whether a
model's tool call becomes an invocation. There is no agent loop.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
import inspect
import json
import logging
import re
from typing import Any, Literal, Protocol

from miax.identity import Identity, IdentityError, IdentityRegistry
from miax.neural.text.messages import ToolSpec

log = logging.getLogger(__name__)

TOOL_ENGINE = 'miax.tools/1'
TOOL_PROVIDER = 'miax.tools.provider/1'
TOOL_TYPE = 'miax.tools.tool/1'
CALL_TYPE = 'miax.tools.call/1'
MAX_RESULT = 16000

_NAME = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
_FORBIDDEN = frozenset({'$ref', 'anyOf', 'oneOf', 'allOf', 'not'})
_TYPES = frozenset({'string', 'number', 'integer', 'boolean', 'array', 'object'})
_RESULT_CODES = frozenset({'ok', 'unknown_tool', 'invalid_arguments', 'denied', 'timed_out', 'failed'})
_TYPE_LABEL = {
    'string': 'a string', 'number': 'a number', 'integer': 'an integer',
    'boolean': 'a boolean', 'array': 'an array', 'object': 'an object',
}
ResultCode = Literal['ok', 'unknown_tool', 'invalid_arguments', 'denied', 'timed_out', 'failed']
RefusalCode = Literal['invalid_name', 'invalid_schema', 'conflict']


class ToolError(Exception):
    """A refused engine operation, identified by a stable code.

    Codes include ``conflict``, ``not_an_authority``, ``unknown_provider``,
    and ``failed``. Identity failures keep their registry codes. A definition
    the engine will not register is a :class:`ToolRefusal`, not a raised error.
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
    """A provider's declaration of one executable tool. The name is the invocation key."""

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
    """The outcome of one attempt. Ordinary failures stay results and are not raised."""

    content: str
    is_error: bool = False
    code: ResultCode = 'ok'
    identity: Identity | None = None

    def __post_init__(self):
        if self.code not in _RESULT_CODES:
            raise ValueError(f'Unknown tool result code: {self.code!r}.')
        if not isinstance(self.content, str):
            raise ValueError('Tool result content must be a string.')
        if self.identity is not None and not isinstance(self.identity, Identity):
            raise TypeError('Tool result identity must be an Identity.')
        # ToolResult(message, True) remains a failure when the caller omits a code.
        if self.is_error and self.code == 'ok':
            object.__setattr__(self, 'code', 'failed')
        elif self.code != 'ok':
            object.__setattr__(self, 'is_error', True)
        else:
            object.__setattr__(self, 'is_error', False)


@dataclass(frozen=True)
class ToolRefusal:
    """One definition the engine did not register."""

    provider_id: str
    name: str
    code: RefusalCode
    message: str


@dataclass(frozen=True)
class RegisteredTool:
    """A tool identity and the definition it was issued for.

    ``identity`` is ``miax.tools.tool/1``. ``definition.name`` is how invoke
    finds it. Those are different facts.
    """

    identity: Identity
    definition: ToolDefinition
    provider_id: str

    def spec(self) -> ToolSpec:
        """The model-facing view. Hints stay on the definition."""
        definition = self.definition
        return ToolSpec(definition.name, definition.description, definition.parameters)


ToolGate = Callable[[RegisteredTool, Mapping[str, Any], Identity], bool | Awaitable[bool]]


class ToolProvider(Protocol):
    """Native tools, a later MCP adapter, or any other mechanism can implement this."""

    id: str
    authority: Identity | None

    def tools(self) -> Sequence[ToolDefinition]: ...
    async def invoke(self, name: str, arguments: Mapping[str, Any]) -> ToolResult | str | Any: ...


class NativeTools:
    """A tool provider backed by Python functions taking keyword arguments."""

    def __init__(self, id: str, *, authority: Identity | None = None):
        self.id = id
        self.authority = authority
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


def _forbidden(value: object) -> str | None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in _FORBIDDEN:
                return f'Schema keyword {key} is not accepted.'
            found = _forbidden(child)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _forbidden(child)
            if found:
                return found
    return None


def _json_copy(value: object) -> object | None:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError):
        return None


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


def _schema_error(schema: object, *, root: bool) -> str | None:
    if not isinstance(schema, dict):
        return 'A schema must be an object.'
    schema_type = schema.get('type')
    if root:
        if schema_type != 'object':
            return 'A tool schema must be an object schema.'
    elif schema_type not in _TYPES:
        return f'Schema type {schema_type!r} is not accepted.'
    if 'additionalProperties' in schema and type(schema['additionalProperties']) is not bool:
        return 'additionalProperties must be a boolean.'
    required = schema.get('required')
    if required is not None and (
            not isinstance(required, list) or any(not isinstance(item, str) or not item for item in required)):
        return 'required must be a list of strings.'
    enum = schema.get('enum')
    if enum is not None:
        if not isinstance(enum, list) or not enum:
            return 'enum must be a non-empty list.'
        if isinstance(schema_type, str) and any(not _matches_type(schema_type, item) for item in enum):
            return 'enum values must match the schema type.'
    properties = schema.get('properties')
    if properties is not None:
        if not isinstance(properties, dict):
            return 'properties must be an object.'
        for name, child in properties.items():
            if not isinstance(name, str) or not name:
                return 'property names must be strings.'
            problem = _schema_error(child, root=False)
            if problem:
                return problem
    if schema_type == 'array' and 'items' in schema:
        return _schema_error(schema['items'], root=False)
    return None


def _prepare_definition(definition: ToolDefinition) -> tuple[ToolDefinition, str] | str:
    """Copy a definition, or return why its schema cannot be registered."""
    parameters = _json_copy(definition.parameters)
    output = None if definition.output is None else _json_copy(definition.output)
    if parameters is None or (definition.output is not None and output is None):
        return 'Schema values must be JSON.'
    for schema in (parameters, output):
        if schema is None:
            continue
        problem = _forbidden(schema) or _schema_error(schema, root=True)
        if problem:
            return problem
    stored = ToolDefinition(definition.name, definition.description, parameters, output, definition.hints)
    signature = json.dumps({
        'description': stored.description,
        'parameters': stored.parameters,
        'output': stored.output,
        'hints': [stored.hints.read_only, stored.hints.destructive, stored.hints.idempotent, stored.hints.open_world],
    }, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return stored, signature


def _enum_equal(value: object, item: object) -> bool:
    if isinstance(value, bool) or isinstance(item, bool):
        return isinstance(value, bool) and isinstance(item, bool) and value == item
    if type(value) in (int, float) and type(item) in (int, float):
        return value == item
    return value == item


def _argument_errors(schema: Mapping[str, Any], value: object, path: str) -> list[str]:
    if not isinstance(schema, dict):
        return [f'{path or "arguments"} does not match the registered schema.']
    expected = schema.get('type')
    if isinstance(expected, str) and not _matches_type(expected, value):
        return [f'{path or "arguments"} must be {_TYPE_LABEL.get(expected, expected)}.']
    messages: list[str] = []
    enum = schema.get('enum')
    if isinstance(enum, list) and not any(_enum_equal(value, item) for item in enum):
        shown = ', '.join(json.dumps(item, ensure_ascii=False) for item in enum)
        messages.append(f'{path or "value"} must be one of: {shown}.')
    if expected == 'object' and isinstance(value, dict):
        properties = schema.get('properties') if isinstance(schema.get('properties'), dict) else {}
        if schema.get('additionalProperties', True) is False:
            unexpected = [f'{path}.{key}' if path else str(key) for key in value if key not in properties]
            if unexpected:
                messages.append('Unexpected arguments: ' + ', '.join(unexpected) + '.')
        required = schema.get('required') if isinstance(schema.get('required'), list) else []
        missing = [f'{path}.{name}' if path else name for name in required if name not in value]
        if missing:
            messages.append('Missing required arguments: ' + ', '.join(missing) + '.')
        for key, child in properties.items():
            if key in value:
                messages.extend(_argument_errors(child, value[key], f'{path}.{key}' if path else key))
    if expected == 'array' and isinstance(value, list) and isinstance(schema.get('items'), dict):
        for index, item in enumerate(value):
            messages.extend(_argument_errors(schema['items'], item, f'{path}[{index}]'))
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
    issuer: Identity
    signature: str


class ToolEngine:
    """Register tools under identities and execute one named tool at a time."""

    def __init__(self, identities: IdentityRegistry | None = None, *, timeout: float = 30,
                 max_result: int = MAX_RESULT):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError('timeout must be a positive number of seconds.')
        if isinstance(max_result, bool) or not isinstance(max_result, int) or max_result < 1:
            raise ValueError('max_result must be a positive integer.')
        if identities is None:
            identities = IdentityRegistry()
        elif not isinstance(identities, IdentityRegistry):
            raise TypeError('identities must be an IdentityRegistry.')
        self._ensure_types(identities)
        self.identities = identities
        self.timeout = float(timeout)
        self.max_result = max_result
        self.gate: ToolGate | None = None
        self._providers: list[ToolProvider] = []
        self._by_name: dict[str, _LiveTool] = {}
        self._order: list[str] = []
        self._refusal_items: list[tuple[ToolProvider, ToolRefusal]] = []
        self._active: set[Identity] = set()

    def bind(self, identities: IdentityRegistry) -> None:
        """Use this registry when no tool or call from the current one is still active."""
        if not isinstance(identities, IdentityRegistry):
            raise TypeError('identities must be an IdentityRegistry.')
        if identities is not self.identities and (self._by_name or self._active):
            raise ToolError('conflict', 'Bind the identity registry before tools are registered.')
        self._ensure_types(identities)
        self.identities = identities

    def add_provider(self, provider: ToolProvider) -> tuple[ToolRefusal, ...]:
        """Register a provider and read its tools. Adding the same provider refreshes it."""
        if provider not in self._providers:
            self._providers.append(provider)
        return self.refresh(provider)

    def refresh(self, provider: ToolProvider) -> tuple[ToolRefusal, ...]:
        """Re-read one provider.

        New names are issued. Removed names are retired. A changed definition
        retires the old tool identity and issues a new one. The same definition
        keeps its identity. A name owned by another provider is refused.
        """
        if provider not in self._providers:
            raise ToolError('unknown_provider', 'Add the provider before refreshing it.')
        issuer = self._issuer(provider)
        provider_id = provider.id if isinstance(getattr(provider, 'id', None), str) else repr(provider)
        try:
            listed = tuple(provider.tools())
        except Exception as error:
            log.exception('Tool provider %s could not list tools', provider_id)
            raise ToolError('failed', f'Tool provider {provider_id} could not list tools: {error}') from error
        refusals: list[ToolRefusal] = []
        accepted: list[tuple[ToolDefinition, str]] = []
        accepted_names: set[str] = set()
        for item in listed:
            prepared, refusal = self._classify(provider_id, item)
            if refusal is not None:
                refusals.append(refusal)
                continue
            assert prepared is not None
            definition, signature = prepared
            if definition.name in accepted_names:
                accepted = [entry for entry in accepted if entry[0].name != definition.name]
                accepted_names.discard(definition.name)
            existing = self._by_name.get(definition.name)
            if existing is not None and existing.provider is not provider:
                refusals.append(ToolRefusal(
                    provider_id, definition.name, 'conflict',
                    f'Tool {definition.name} is already registered by {existing.tool.provider_id}.',
                ))
                continue
            accepted_names.add(definition.name)
            accepted.append((definition, signature))
        for refusal in refusals:
            log.error('Refused tool %r from %s (%s): %s', refusal.name, refusal.provider_id, refusal.code, refusal.message)
        for name, live in tuple(self._by_name.items()):
            if live.provider is provider and name not in accepted_names:
                self._retire_tool(live)
        for definition, signature in accepted:
            live = self._by_name.get(definition.name)
            if live is not None and live.provider is provider and live.signature == signature:
                continue
            index = None
            if live is not None and live.provider is provider:
                index = self._order.index(definition.name)
                self._retire_tool(live)
            self._issue_tool(provider, issuer, definition, signature, index)
        self._refusal_items = [item for item in self._refusal_items if item[0] is not provider]
        self._refusal_items.extend((provider, refusal) for refusal in refusals)
        return tuple(refusals)

    def remove_provider(self, provider: ToolProvider) -> None:
        """Drop a provider and retire the tool identities it registered."""
        if provider in self._providers:
            self._providers.remove(provider)
        for live in tuple(self._by_name.values()):
            if live.provider is provider:
                self._retire_tool(live)
        self._refusal_items = [item for item in self._refusal_items if item[0] is not provider]

    @property
    def providers(self) -> tuple[ToolProvider, ...]:
        return tuple(self._providers)

    @property
    def refusals(self) -> tuple[ToolRefusal, ...]:
        """Definitions refused by the latest refresh of each provider."""
        return tuple(refusal for _, refusal in self._refusal_items)

    def specs(self) -> tuple[RegisteredTool, ...]:
        """Registered tools in registration order. This does not ask providers again."""
        return tuple(self._by_name[name].tool for name in self._order)

    async def invoke(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        """Run one named tool. Ordinary failures are results and are not raised."""
        live = self._by_name.get(name) if isinstance(name, str) else None
        if live is None:
            return ToolResult(f'Unknown tool: {name}.', code='unknown_tool')
        if isinstance(arguments, Mapping):
            checked = dict(arguments)
            errors = _argument_errors(live.tool.definition.parameters, checked, '')
            problem = ' '.join(errors) if errors else None
        else:
            checked = {}
            problem = 'Arguments must be an object.'
        call = self._mint_call(live)
        try:
            if problem is not None:
                return self._result(problem, 'invalid_arguments', call)
            gate = self.gate
            if gate is not None:
                if not callable(gate):
                    return self._result(f'The tool {name} failed: the gate is not callable.', 'failed', call)
                try:
                    decision = gate(live.tool, checked, call)
                    if inspect.isawaitable(decision):
                        decision = await decision
                except Exception as error:  # noqa: BLE001 - the attempt still finishes as a result
                    log.exception('Tool gate failed for %s', name)
                    return self._result(f'The tool {name} failed: {error}', 'failed', call)
                if decision is not True:
                    return self._result(f'The tool {name} was denied.', 'denied', call)
            try:
                async with asyncio.timeout(self.timeout):
                    value = await live.provider.invoke(name, checked)
            except TimeoutError:
                return self._result(f'The tool {name} did not finish in time.', 'timed_out', call)
            except Exception as error:  # noqa: BLE001 - reported to the caller, not raised
                log.exception('Tool %s failed', name)
                return self._result(f'The tool {name} failed: {error}', 'failed', call)
            content = _text(value)
            code: ResultCode = 'failed' if isinstance(value, ToolResult) and value.is_error else 'ok'
            return self._result(content, code, call)
        finally:
            self._retire_identity(call, live.issuer)

    def _ensure_types(self, identities: IdentityRegistry) -> None:
        # Same can_issue and durable is the same definition. The first registrar stays.
        missing: list[str] = []
        for type_id in (TOOL_TYPE, CALL_TYPE):
            try:
                current = identities.definition(type_id)
            except IdentityError as error:
                if error.code != 'unknown_type':
                    raise ToolError(error.code, str(error)) from error
                missing.append(type_id)
                continue
            if current.can_issue or current.durable:
                raise ToolError('conflict', f'{type_id} cannot issue identities or outlive the process.')
        for type_id in missing:
            identities.register_type(type_id, authority=identities.root, can_issue=False, durable=False)

    def _issuer(self, provider: ToolProvider) -> Identity:
        authority = getattr(provider, 'authority', None)
        provider_id = getattr(provider, 'id', provider)
        if not isinstance(authority, Identity):
            raise ToolError('not_an_authority', f'Tool provider {provider_id} has no authority.')
        try:
            record = self.identities.resolve(authority)
        except IdentityError as error:
            raise ToolError(error.code, str(error)) from error
        if record.state != 'active':
            raise ToolError('retired', f'Tool provider {provider_id} authority is retired.')
        if authority != self.identities.root:
            try:
                registration = self.identities.definition(record.type_id)
            except IdentityError as error:
                raise ToolError(error.code, str(error)) from error
            if not registration.can_issue:
                raise ToolError('not_an_authority', f'Tool provider {provider_id} authority cannot issue identities.')
        return authority

    def _classify(self, provider_id: str, item: object) -> tuple[tuple[ToolDefinition, str] | None, ToolRefusal | None]:
        if not isinstance(item, ToolDefinition):
            name = item if isinstance(item, str) else ''
            return None, ToolRefusal(provider_id, name if isinstance(name, str) else '', 'invalid_name',
                                     'A tool definition must be a ToolDefinition.')
        if not isinstance(item.name, str) or not _NAME.match(item.name):
            shown = item.name if isinstance(item.name, str) else ''
            return None, ToolRefusal(provider_id, shown, 'invalid_name', f'Invalid tool name: {item.name!r}.')
        prepared = _prepare_definition(item)
        if isinstance(prepared, str):
            return None, ToolRefusal(provider_id, item.name, 'invalid_schema', prepared)
        return prepared, None

    def _issue_tool(self, provider: ToolProvider, issuer: Identity, definition: ToolDefinition, signature: str,
                    index: int | None = None) -> None:
        try:
            identity = self.identities.issue(TOOL_TYPE, issuer=issuer)
        except IdentityError as error:
            raise ToolError(error.code, str(error)) from error
        provider_id = provider.id if isinstance(getattr(provider, 'id', None), str) else repr(provider)
        self._store(_LiveTool(RegisteredTool(identity, definition, provider_id), provider, issuer, signature), index)

    def _store(self, live: _LiveTool, index: int | None = None) -> None:
        name = live.tool.definition.name
        self._by_name[name] = live
        if name in self._order:
            return
        if index is None:
            self._order.append(name)
        else:
            self._order.insert(index, name)

    def _retire_tool(self, live: _LiveTool) -> None:
        name = live.tool.definition.name
        self._by_name.pop(name, None)
        if name in self._order:
            self._order.remove(name)
        self._retire_identity(live.tool.identity, live.issuer)

    def _mint_call(self, live: _LiveTool) -> Identity:
        try:
            call = self.identities.issue(CALL_TYPE, issuer=live.issuer)
        except IdentityError as error:
            raise ToolError(error.code, str(error)) from error
        self._active.add(call)
        try:
            self.identities.relate(call, 'invokes', live.tool.identity)
        except IdentityError as error:
            self._retire_identity(call, live.issuer)
            raise ToolError(error.code, str(error)) from error
        return call

    def _retire_identity(self, identity: Identity, issuer: Identity) -> None:
        try:
            record = self.identities.resolve(identity)
            if record.state != 'retired':
                self.identities.retire(identity, issuer=issuer)
        except IdentityError as error:
            if error.code != 'retired':
                raise ToolError(error.code, str(error)) from error
        self._active.discard(identity)

    def _result(self, content: str, code: ResultCode, call: Identity) -> ToolResult:
        if len(content) > self.max_result:
            content = content[:self.max_result] + '\n[Result truncated.]'
        return ToolResult(content, code=code, identity=call)
