"""Speech-to-text contracts. Transcription does not create assistant interactions."""

from dataclasses import dataclass
from typing import Protocol

from miax.audio import PreparedAudio


class TranscriptionError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    model: str


class Transcriber(Protocol):
    @property
    def available(self) -> bool:
        """Whether required resources are present; loading can remain lazy."""
        ...

    async def transcribe(self, audio: PreparedAudio, *, language: str) -> Transcript: ...

    async def close(self) -> None: ...
