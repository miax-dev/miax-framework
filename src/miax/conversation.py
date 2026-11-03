from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


class ModelError(Exception):
    """A provider failure with a user-facing message, rather than raw upstream data."""

    def __init__(self, code: str, message: str, status: int = 502):
        super().__init__(message)
        self.code = code
        self.status = status


class ChatModel(Protocol):
    async def complete(self, messages: Sequence[Message]) -> str: ...


@dataclass(frozen=True)
class Assistant:
    model: ChatModel
    instructions: str

    async def reply(self, history: Sequence[Message]) -> Message:
        content = await self.model.complete(
            [Message("system", self.instructions), *history]
        )
        if not isinstance(content, str) or not content.strip():
            raise ModelError("empty_response", "The model returned an empty response. Please try again.")
        return Message("assistant", content)
