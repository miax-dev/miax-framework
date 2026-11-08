"""Piper CLI adapter. Installation is explicit and owned by the consuming app.

One owned process per utterance makes cancellation stop inference, rather than
abandoning a thread. No server, downloads, device access, or chat-model selection.
"""
import asyncio
import io
from pathlib import Path
import tempfile
import wave

from miax.audio import AudioClip, terminate
from .synthesis import SynthesisError, VoiceProfile


class PiperSynthesizer:
    def __init__(self, executable: Path, *, module: bool = True, timeout: float = 120, max_seconds: int = 600):
        # module=True runs `executable -m piper` (a Python environment); False runs a standalone Piper executable.
        self.executable = executable
        self.module = module
        self.timeout = timeout
        self.max_seconds = max_seconds
        self._process: asyncio.subprocess.Process | None = None
        self._busy = False
        self._closed = False

    def available(self, profile: VoiceProfile) -> bool:
        return (not self._closed and self.executable.is_file() and profile.model.is_file()
                and Path(str(profile.model) + ".json").is_file())

    async def synthesize(self, text: str, *, profile: VoiceProfile) -> AudioClip:
        if not text.strip() or len(text) > 8000:
            raise SynthesisError("invalid_speech_text", "Read-aloud requires 1–8000 characters of text.")
        if profile.speaker_id < 0 or not .5 <= profile.length_scale <= 2:
            raise SynthesisError("invalid_voice_profile", "Unsupported voice settings.")
        if not self.available(profile):
            raise SynthesisError("synthesis_unavailable", "Complete read-aloud setup before speaking.")
        if self._busy:
            raise SynthesisError("synthesis_busy", "Another read-aloud is being prepared.")
        self._busy = True
        try:
            with tempfile.TemporaryDirectory(prefix="miax-synthesis-") as directory:
                output = Path(directory) / "speech.wav"
                try:
                    self._process = await asyncio.create_subprocess_exec(
                        str(self.executable), *(("-m", "piper") if self.module else ()), "--model", str(profile.model),
                        "--speaker", str(profile.speaker_id), "--length-scale", str(profile.length_scale),
                        "--output-file", str(output), stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
                    async with asyncio.timeout(self.timeout):
                        await self._process.communicate(text.encode("utf-8"))
                    if self._process.returncode or not output.is_file():
                        raise SynthesisError("synthesis_failed", "Read-aloud could not be generated.")
                    # Bound returned audio and validate the portable output format.
                    if output.stat().st_size > self.max_seconds * 48000 * 2 + 4096:
                        raise ValueError("Audio exceeds limit")
                    data = output.read_bytes()
                    with wave.open(io.BytesIO(data), "rb") as audio:
                        if (audio.getnchannels() != 1 or audio.getsampwidth() != 2
                                or not 8000 <= audio.getframerate() <= 48000
                                or not 0 < audio.getnframes() <= self.max_seconds * audio.getframerate()):
                            raise ValueError("Invalid audio")
                    return AudioClip(data, "audio/wav")
                except TimeoutError as error:
                    raise SynthesisError("synthesis_timeout", "Read-aloud took too long. Try a shorter reply.") from error
                except (OSError, ValueError, wave.Error, EOFError) as error:
                    raise SynthesisError("synthesis_failed", "Read-aloud could not be generated. Check its installation.") from error
                finally:
                    if self._process:
                        await terminate(self._process)
                        self._process = None
        finally:
            self._busy = False

    async def close(self) -> None:
        self._closed = True
        if self._process:
            await terminate(self._process)
