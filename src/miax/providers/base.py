"""Contracts for text-chat generation and configured provider connections."""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Protocol

from ..messages import Message
from ..models import ModelInfo


class ChatProvider(Protocol):
    async def list_models(self) -> Sequence[ModelInfo]: ...
    async def complete(self, messages: Sequence[Message], *, model: str) -> str: ...
    def stream(self, messages: Sequence[Message], *, model: str) -> AsyncIterator[str]: ...


@dataclass(frozen=True)
class ModelConnection:
    id: str
    name: str
    kind: str
    provider: ChatProvider
