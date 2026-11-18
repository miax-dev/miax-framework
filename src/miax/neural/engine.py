"""MIAX Neural Engine: inference over configured model connections.

The engine provides inference only. Agents decide what to ask, which tools to
offer and what to do with a structured reply.
"""

from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass

from ..messages import Message, ToolCall, ToolSpec
from ..providers.base import ModelConnection
from ..providers.errors import ProviderError

NEURAL_ENGINE = 'miax.neural/1'


@dataclass(frozen=True)
class InferenceTarget:
    """One captured connection and model. Reconfiguration never changes an in-flight target."""

    connection: ModelConnection
    model: str

    @property
    def supports_tools(self) -> bool:
        provider = self.connection.provider
        return callable(getattr(provider, 'complete_turn', None)) and callable(getattr(provider, 'stream_turn', None))

    async def complete(self, messages: Sequence[Message], *, tools: Sequence[ToolSpec] = ()) -> Message:
        provider = self.connection.provider
        if tools and self.supports_tools:
            reply = await provider.complete_turn(messages, model=self.model, tools=tools)
        else:
            reply = Message('assistant', await provider.complete(messages, model=self.model))
        if not isinstance(reply.content, str) or (not reply.content.strip() and not reply.tool_calls):
            raise ProviderError('empty_response', 'The model returned an empty response.')
        return reply

    def stream(self, messages: Sequence[Message], *, tools: Sequence[ToolSpec] = ()) -> AsyncIterator[str | ToolCall]:
        """Yield text deltas and tool calls. Only clean exhaustion means a complete turn."""
        provider = self.connection.provider
        source = (provider.stream_turn(messages, model=self.model, tools=tools) if tools and self.supports_tools
                  else provider.stream(messages, model=self.model))

        async def generate():
            async with aclosing(source) as items:
                async for item in items:
                    if isinstance(item, ToolCall):
                        yield item
                    elif not isinstance(item, str):
                        raise ProviderError('invalid_response', 'The provider returned an unexpected response.')
                    elif item:
                        yield item
        return generate()


class NeuralEngine:
    """Owns the live connection set. ``connections`` is shared by reference with legacy runners."""

    def __init__(self, connections: Mapping[str, ModelConnection] | None = None):
        self.connections: dict[str, ModelConnection] = dict(connections or {})

    def replace(self, connections: Mapping[str, ModelConnection]):
        # Mutate in place so every holder of this mapping sees the new configuration.
        self.connections.clear()
        self.connections.update(connections)

    def target(self, connection_id: str, model: str) -> InferenceTarget:
        connection = self.connections.get(connection_id)
        if connection is None:
            raise ProviderError('connection_not_available', 'The selected connection is no longer available.')
        return InferenceTarget(connection, model)
