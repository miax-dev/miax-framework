"""Portable audio payloads and prepared mono PCM."""

from dataclasses import dataclass
import io
import wave


@dataclass(frozen=True)
class AudioClip:
    content: bytes
    media_type: str
    # None means the capturing device did not expose its effective setting.
    noise_suppression: bool | None = None


@dataclass(frozen=True)
class PreparedAudio:
    pcm: bytes
    sample_rate: int = 16000
    processing: tuple[str, ...] = ()

    @property
    def duration_seconds(self) -> float:
        return len(self.pcm) / (2 * self.sample_rate)

    def wav(self) -> bytes:
        result = io.BytesIO()
        with wave.open(result, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(self.sample_rate)
            output.writeframes(self.pcm)
        return result.getvalue()
