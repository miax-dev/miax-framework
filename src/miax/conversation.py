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
    size_bytes: int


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
class Assistant:
    provider: ModelProvider
    instructions: str

    async def reply(self, history: Sequence[Message], *, model: str) -> Message:
        content = await self.provider.complete(
            [Message("system", self.instructions), *history], model=model
        )
        if not isinstance(content, str) or not content.strip():
            raise ModelError("empty_response", "The model returned an empty response. Please try again.")
        return Message("assistant", content)
