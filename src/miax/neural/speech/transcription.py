"""Speech-to-text contracts. Transcription does not create assistant interactions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    model: str
