"""Small, transport-independent conversation contracts and execution."""

from collections.abc import Sequence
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
