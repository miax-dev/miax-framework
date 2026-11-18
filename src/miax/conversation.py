"""Stateless text conversations using a caller-owned Neural Engine."""

from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
from dataclasses import dataclass

from .messages import Message
from .neural import InferenceDelta, InferenceSnapshot, NeuralEngine, TextGeneration
from .providers.errors import ProviderError


@dataclass
class ConversationRunner:
    """Generate text turns from supplied instructions, history, and selection."""

    neural: NeuralEngine
    instructions: str

    async def reply(self, history: Sequence[Message], *, connection_id: str, model: str) -> Message:
        # Capture the connection before awaiting: configuration can change while
        # another request is in flight, but its selected provider must not.
        connection = self.neural.connections.get(connection_id)
        if connection is None:
            raise ProviderError("connection_not_available", "The selected connection is no longer available.")
        request = self.neural.infer(TextGeneration(
            connection, model, [Message("system", self.instructions), *history], stream=False
        ))
        try:
            return await request.result()
        finally:
            await request.aclose()

    def stream_reply(self, history: Sequence[Message], *, connection_id: str, model: str) -> AsyncIterator[str]:
        """Yield text deltas. Only clean exhaustion means a complete reply.

        Capture the provider immediately, including before a host schedules a
        background task. Close/cancel the iterator to close the provider response.
        Hosts own persistence and turn status. No retries or fallback occur.
        """
        connection = self.neural.connections.get(connection_id)
        messages = [Message("system", self.instructions), *history]

        async def stream():
            if connection is None:
                raise ProviderError("connection_not_available", "The selected connection is no longer available.")
            request = self.neural.infer(TextGeneration(connection, model, messages))
            try:
                received = 0
                async with aclosing(request.events()) as events:
                    async for event in events:
                        if isinstance(event, InferenceSnapshot):
                            chunk = event.output.content[received:]
                            received = len(event.output.content)
                        elif isinstance(event, InferenceDelta) and isinstance(event.delta, str):
                            chunk = event.delta
                            received += len(chunk)
                        else:
                            continue
                        if chunk:
                            yield chunk
                await request.result()
            finally:
                await request.aclose()
        return stream()
