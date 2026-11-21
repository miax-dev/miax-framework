"""MIAX Tool Engine: discovery and execution across tool providers.

The engine handles tool mechanics only. Agents decide when to call tools.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
import inspect
import json
import logging
import re
from typing import Any, Protocol

log = logging.getLogger(__name__)

TOOL_ENGINE = 'miax.tools/1'
TOOL_PROVIDER = 'miax.tools.provider/1'

_NAME = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
MAX_RESULT = 16000


@dataclass(frozen=True)
class ToolDefinition:
    """Metadata for a registered executable tool."""

    name: str
    description: str
    parameters: Mapping[str, Any] = field(default_factory=lambda: {'type': 'object', 'properties': {}})


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False


class ToolProvider(Protocol):
    """Native tools, an MCP adapter or any other mechanism can implement this."""

    id: str

    def tools(self) -> Sequence[ToolDefinition]: ...
    async def invoke(self, name: str, arguments: Mapping[str, Any]) -> ToolResult | str | Any: ...


class NativeTools:
    """A tool provider backed by Python functions taking keyword arguments."""

    def __init__(self, id: str):
        self.id = id
        self._tools: dict[str, tuple[ToolDefinition, Callable[..., Any | Awaitable[Any]]]] = {}

    def add(self, definition: ToolDefinition, function: Callable[..., Any | Awaitable[Any]]):
        if not _NAME.match(definition.name):
            raise ValueError(f'Invalid tool name: {definition.name!r}')
        self._tools[definition.name] = (definition, function)

    def tool(self, name: str, description: str, parameters: Mapping[str, Any] | None = None):
        """Decorator form of :meth:`add`."""
        def register(function):
            definition = (ToolDefinition(name, description) if parameters is None
                          else ToolDefinition(name, description, parameters))
            self.add(definition, function)
            return function
        return register

    def tools(self) -> Sequence[ToolDefinition]:
        return tuple(definition for definition, _ in self._tools.values())

    async def invoke(self, name: str, arguments: Mapping[str, Any]):
        _, function = self._tools[name]
        result = function(**arguments)
        return await result if inspect.isawaitable(result) else result


def _missing(spec: ToolDefinition, arguments: Mapping[str, Any]) -> list[str]:
    required = spec.parameters.get('required', ()) if isinstance(spec.parameters, Mapping) else ()
    return [name for name in required if name not in arguments]


def _text(value) -> str:
    if isinstance(value, ToolResult):
        return value.content
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


class ToolEngine:
    def __init__(self, *, timeout: float = 30):
        self.timeout = timeout
        self._providers: list[ToolProvider] = []

    def add_provider(self, provider: ToolProvider):
        if provider not in self._providers:
            self._providers.append(provider)

    def remove_provider(self, provider: ToolProvider):
        if provider in self._providers:
            self._providers.remove(provider)

    @property
    def providers(self) -> tuple[ToolProvider, ...]:
        return tuple(self._providers)

    def _catalog(self) -> dict[str, tuple[ToolDefinition, ToolProvider]]:
        catalog: dict[str, tuple[ToolDefinition, ToolProvider]] = {}
        for provider in self._providers:
            try:
                specs = provider.tools()
            except Exception:  # noqa: BLE001 - one broken provider must not hide the others
                log.exception('Tool provider %s could not list tools', getattr(provider, 'id', provider))
                continue
            for spec in specs:
                if not _NAME.match(spec.name):
                    log.warning('Ignoring invalid tool name %r from %s', spec.name, provider.id)
                elif spec.name in catalog:
                    log.warning('Tool %s from %s is shadowed by %s', spec.name, provider.id, catalog[spec.name][1].id)
                else:
                    catalog[spec.name] = (spec, provider)
        return catalog

    def specs(self) -> tuple[ToolDefinition, ...]:
        return tuple(spec for spec, _ in self._catalog().values())

    async def invoke(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        """Execute one named tool and report ordinary failures as results."""
        found = self._catalog().get(name)
        if found is None:
            return ToolResult(f'Unknown tool: {name}.', True)
        spec, provider = found
        arguments = dict(arguments)
        missing = _missing(spec, arguments)
        if missing:
            return ToolResult('Missing required arguments: ' + ', '.join(missing) + '.', True)
        try:
            async with asyncio.timeout(self.timeout):
                value = await provider.invoke(name, arguments)
        except TimeoutError:
            return ToolResult(f'The tool {name} did not finish in time.', True)
        except TypeError as error:
            return ToolResult(f'Invalid arguments for {name}: {error}', True)
        except Exception as error:  # noqa: BLE001 - reported to the caller, not raised
            log.exception('Tool %s failed', name)
            return ToolResult(f'The tool {name} failed: {error}', True)
        content = _text(value)
        if len(content) > MAX_RESULT:
            content = content[:MAX_RESULT] + '\n[Result truncated.]'
        return ToolResult(content, isinstance(value, ToolResult) and value.is_error)
