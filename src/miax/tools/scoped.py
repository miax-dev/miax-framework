"""Caller-scoped tools.

The Tool Engine is caller-agnostic. Scoped tools receive the calling agent's scope
(agent id, context id and runtime handles) and are executed by the caller's own loop.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
import inspect
import json
from typing import Any

from .engine import ToolDefinition, ToolHints, ToolResult

type Scope = Mapping[str, Any]
type ScopedHandler = Callable[..., Any | Awaitable[Any]]


class ScopedTools:
    def __init__(self, id: str):
        self.id = id
        self._tools: dict[str, tuple[ToolDefinition, ScopedHandler]] = {}

    def tool(self, name: str, description: str, parameters: Mapping[str, Any] | None = None, *,
             hints: ToolHints | None = None):
        """Register `handler(scope, **arguments)`."""
        def register(function: ScopedHandler):
            self._tools[name] = (ToolDefinition(
                name, description, parameters or {'type': 'object', 'properties': {}}, None, hints or ToolHints()),
                function)
            return function
        return register

    def merge(self, *others: 'ScopedTools') -> 'ScopedTools':
        merged = ScopedTools(self.id)
        for source in (self, *others):
            merged._tools.update(source._tools)
        return merged

    def tools(self) -> Sequence[ToolDefinition]:
        return tuple(definition for definition, _ in self._tools.values())

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    async def invoke(self, name: str, arguments: Mapping[str, Any], scope: Scope) -> ToolResult:
        if name not in self._tools:
            return ToolResult(f'Unknown tool {name}.', True, 'unknown_tool')
        try:
            result = self._tools[name][1](scope, **arguments)
            result = await result if inspect.isawaitable(result) else result
        except TypeError as error:
            return ToolResult(f'Invalid arguments for {name}: {error}', True, 'invalid_arguments')
        except Exception as error:
            return ToolResult(f'{name} failed: {getattr(error, "code", type(error).__name__)}: {error}', True)
        if isinstance(result, ToolResult):
            return result
        return ToolResult(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str))
