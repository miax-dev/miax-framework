"""Independent text-to-speech contracts; hosts select profiles, interfaces play audio."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VoiceProfile:
    id: str
    model: Path
    speaker_id: int = 0
    length_scale: float = 1.0
