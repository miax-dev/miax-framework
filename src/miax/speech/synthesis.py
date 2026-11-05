"""Independent text-to-speech contracts; hosts select profiles, interfaces play audio."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from miax.audio import AudioClip


class SynthesisError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class VoiceProfile:
    id: str
    model: Path
    speaker_id: int = 0
    length_scale: float = 1.0


class Synthesizer(Protocol):
    def available(self, profile: VoiceProfile) -> bool: ...
    async def synthesize(self, text: str, *, profile: VoiceProfile) -> AudioClip: ...
    async def close(self) -> None: ...
