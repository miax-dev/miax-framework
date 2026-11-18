"""Contracts for chat generation, optional tool calling and configured connections."""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Protocol

from ..messages import Message, ToolCall, ToolSpec
from ..models import ModelInfo


class ChatProvider(Protocol):
    async def list_models(self) -> Sequence[ModelInfo]: ...
    async def complete(self, messages: Sequence[Message], *, model: str) -> str: ...
    def stream(self, messages: Sequence[Message], *, model: str) -> AsyncIterator[str]: ...


class ToolCallingProvider(ChatProvider, Protocol):
    """Optional extension: a turn may request tools instead of, or after, text."""

    async def complete_turn(self, messages: Sequence[Message], *, model: str,
                            tools: Sequence[ToolSpec] = ()) -> Message: ...
    def stream_turn(self, messages: Sequence[Message], *, model: str,
                    tools: Sequence[ToolSpec] = ()) -> AsyncIterator[str | ToolCall]: ...


@dataclass(frozen=True)
class ModelConnection:
    id: str
    name: str
    kind: str
    provider: ChatProvider
