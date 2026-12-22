"""Tool providers whose handlers receive host-supplied caller scope."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
import inspect
import json
import logging
from typing import Any

from .engine import ToolDefinition, ToolHints, ToolInvocationContext, ToolResult

log = logging.getLogger(__name__)

type Scope = Mapping[str, Any]
type ScopedHandler = Callable[..., Any | Awaitable[Any]]


class ScopedTools:
    def __init__(self, id: str, *, guidance: str = ''):
        if not isinstance(guidance, str):
            raise TypeError('Tool guidance must be text.')
        self.id = id
        self.guidance = guidance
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
        merged = ScopedTools(self.id, guidance='\n\n'.join(
            dict.fromkeys(source.guidance for source in (self, *others) if source.guidance)))
        for source in (self, *others):
            merged._tools.update(source._tools)
        return merged

    def tools(self) -> Sequence[ToolDefinition]:
        return tuple(definition for definition, _ in self._tools.values())

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    async def invoke_with_context(self, name: str, arguments: Mapping[str, Any],
                                  context: ToolInvocationContext | None) -> ToolResult:
        if context is None:
            return ToolResult('This tool needs caller context.', code='unavailable')
        scope = {
            **context.scope, 'agent_id': context.agent_id, 'context_id': context.context_id,
            'request_id': context.request_id, 'origin_request_id': context.origin_request_id,
            'inputs': context.inputs,
        }
        return await self.invoke(name, arguments, scope)

    async def invoke(self, name: str, arguments: Mapping[str, Any], scope: Scope | None = None) -> ToolResult:
        if scope is None:
            return ToolResult('This tool needs caller context.', code='unavailable')
        if name not in self._tools:
            return ToolResult(f'Unknown tool {name}.', True, 'unknown_tool')
        try:
            result = self._tools[name][1](scope, **arguments)
            result = await result if inspect.isawaitable(result) else result
        except TypeError as error:
            return ToolResult(f'Invalid arguments for {name}: {error}', True, 'invalid_arguments')
        except Exception as error:
            if not isinstance(getattr(error, 'code', None), str):
                # Typed errors are expected outcomes; only an unexpected one needs its stack.
                log.warning('Tool %s raised %s', name, type(error).__name__, exc_info=error,
                            extra={'event': 'tool.raised', 'attributes': {'tool': name}})
            return ToolResult(f'{name} failed: {getattr(error, "code", type(error).__name__)}: {error}', True)
        if isinstance(result, ToolResult):
            return result
        return ToolResult(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str))
