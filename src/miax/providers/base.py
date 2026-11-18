"""Contracts for chat generation, optional tool calling and configured connections."""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeGuard

from ..messages import Message, ToolCall, ToolSpec
from ..models import ModelInfo


class ModelProvider(Protocol):
    """Legacy chat listings; non-chat providers return an empty listing."""

    async def list_models(self) -> Sequence[ModelInfo]: ...


class CompletionProvider(ModelProvider, Protocol):
    async def complete(self, messages: Sequence[Message], *, model: str) -> str: ...


class StreamingProvider(ModelProvider, Protocol):
    def stream(self, messages: Sequence[Message], *, model: str) -> AsyncIterator[str]: ...


class ChatProvider(CompletionProvider, StreamingProvider, Protocol):
    pass


def supports_completion(provider: ModelProvider) -> TypeGuard[CompletionProvider]:
    return callable(getattr(provider, 'complete', None))


def supports_streaming(provider: ModelProvider) -> TypeGuard[StreamingProvider]:
    return callable(getattr(provider, 'stream', None))


class ToolCallingProvider(ModelProvider, Protocol):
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
    provider: ModelProvider
