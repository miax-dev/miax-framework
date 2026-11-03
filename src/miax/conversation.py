"""Small, transport-independent conversation contracts and execution."""

from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class ModelInfo:
    name: str
    size_bytes: int | None = None


class ModelError(Exception):
    """A provider failure with a safe user-facing message."""

    def __init__(self, code: str, message: str, status: int = 502):
        super().__init__(message)
        self.code = code
        self.status = status


class ModelProvider(Protocol):
    async def list_models(self) -> Sequence[ModelInfo]: ...
    async def complete(self, messages: Sequence[Message], *, model: str) -> str: ...
    def stream(self, messages: Sequence[Message], *, model: str) -> AsyncIterator[str]: ...


@dataclass(frozen=True)
class ModelConnection:
    id: str
    name: str
    kind: str
    provider: ModelProvider


@dataclass
class Assistant:
    connections: dict[str, ModelConnection]
    instructions: str

    async def reply(self, history: Sequence[Message], *, connection_id: str, model: str) -> Message:
        # Capture the connection before awaiting: configuration can change while
        # another request is in flight, but its selected provider must not.
        connection = self.connections.get(connection_id)
        if connection is None:
            raise ModelError("connection_not_available", "This connection is no longer available. Choose another model.", 409)
        content = await connection.provider.complete(
            [Message("system", self.instructions), *history], model=model
        )
        if not isinstance(content, str) or not content.strip():
            raise ModelError("empty_response", "The model returned an empty response. Please try again.")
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
                raise ModelError("connection_not_available", "This connection is no longer available. Choose another model.", 409)
            received_text = False
            async with aclosing(connection.provider.stream(messages, model=model)) as chunks:
                async for chunk in chunks:
                    if not isinstance(chunk, str):
                        raise ModelError("invalid_response", "The provider returned an unexpected response.")
                    received_text |= bool(chunk.strip())
                    if chunk:
                        yield chunk
            if not received_text:
                raise ModelError("empty_response", "The model returned an empty response. Please try again.")
        return stream()
