"""Compose instructions, history, and an explicit provider selection for text chat."""

from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
from dataclasses import dataclass

from .messages import Message
from .providers.base import ModelConnection, supports_completion, supports_streaming
from .providers.errors import ProviderError


@dataclass
class ConversationRunner:
    """Generate text turns from supplied instructions, history, and selection."""

    connections: dict[str, ModelConnection]
    instructions: str

    async def reply(self, history: Sequence[Message], *, connection_id: str, model: str) -> Message:
        # Capture the connection before awaiting: configuration can change while
        # another request is in flight, but its selected provider must not.
        connection = self.connections.get(connection_id)
        if connection is None:
            raise ProviderError("connection_not_available", "The selected connection is no longer available.")
        provider = connection.provider
        if not supports_completion(provider):
            raise ProviderError('capability_unsupported', 'This connection does not support text chat.')
        content = await provider.complete(
            [Message("system", self.instructions), *history], model=model
        )
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("empty_response", "The model returned an empty response.")
        return Message("assistant", content)

    def stream_reply(self, history: Sequence[Message], *, connection_id: str, model: str) -> AsyncIterator[str]:
        """Yield text deltas. Only clean exhaustion means a complete reply.

        Capture the provider immediately, including before a host schedules a
        background task. Close/cancel the iterator to close the provider response.
        Hosts own persistence and turn status. No retries or fallback occur.
        """
        connection = self.connections.get(connection_id)
        messages = [Message("system", self.instructions), *history]

        async def stream():
            if connection is None:
                raise ProviderError("connection_not_available", "The selected connection is no longer available.")
            provider = connection.provider
            if not supports_streaming(provider):
                raise ProviderError('capability_unsupported', 'This connection does not support text chat.')
            received_text = False
            async with aclosing(provider.stream(messages, model=model)) as chunks:
                async for chunk in chunks:
                    if not isinstance(chunk, str):
                        raise ProviderError("invalid_response", "The provider returned an unexpected response.")
                    received_text |= bool(chunk.strip())
                    if chunk:
                        yield chunk
            if not received_text:
                raise ProviderError("empty_response", "The model returned an empty response.")
        return stream()
