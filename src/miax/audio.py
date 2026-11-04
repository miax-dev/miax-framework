"""Bounded, interface-independent audio preparation using FFmpeg."""

import asyncio
from dataclasses import dataclass
import io
import shutil
import wave


class AudioError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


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


async def terminate(process: asyncio.subprocess.Process) -> None:
    """Stop only a process owned by this operation, with a bounded grace period."""
    if process.returncode is None:
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(process.wait(), 2)
        except TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()


class FFmpegAudioProcessor:
    FORMATS = {"audio/webm": "matroska", "audio/ogg": "ogg", "audio/mp4": "mov",
               "audio/wav": "wav", "audio/x-wav": "wav"}

    def __init__(self, executable: str = "ffmpeg", *, max_bytes: int = 10 * 1024 * 1024,
                 max_seconds: int = 120, timeout: float = 20):
        self.executable = executable
        self.max_bytes = max_bytes
        self.max_seconds = max_seconds
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return shutil.which(self.executable) is not None

    async def prepare(self, clip: AudioClip, *, denoise: bool = True) -> PreparedAudio:
        media_type = clip.media_type.split(";", 1)[0].strip().lower()
        if media_type not in self.FORMATS:
            raise AudioError("unsupported_audio", "This audio format is not supported.")
        if not clip.content:
            raise AudioError("empty_audio", "The recording is empty. Try recording again.")
        if len(clip.content) > self.max_bytes:
            raise AudioError("audio_too_large", "The recording exceeds the upload limit.")
        if not self.available:
            raise AudioError("audio_unavailable", "FFmpeg is unavailable. Complete speech setup first.")
        # Device denoising is an explicit optional stage. Avoid applying the same
        # enhancement twice; the portable denoiser also accepts raw device input.
        use_denoiser = denoise and clip.noise_suppression is not True
        filters = ["afftdn=nr=6:tn=1:gs=5"] if use_denoiser else []
        command = [self.executable, "-hide_banner", "-loglevel", "error", "-nostdin",
                   "-protocol_whitelist", "pipe", "-f", self.FORMATS[media_type], "-i", "pipe:0",
                   "-map", "0:a:0", "-vn", "-t", str(self.max_seconds + .01)]
        if filters:
            command += ["-af", ",".join(filters)]
        command += ["-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
        try:
            process = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        except OSError as error:
            raise AudioError("audio_unavailable", "The audio processor could not be started.") from error
        try:
            async with asyncio.timeout(self.timeout):
                pcm, _ = await process.communicate(clip.content)
            if process.returncode or not pcm:
                raise AudioError("invalid_audio", "The recording could not be decoded.")
            if len(pcm) > self.max_seconds * 32000:
                raise AudioError("audio_too_long", f"Recordings can be at most {self.max_seconds} seconds.")
            path = ["decode", "mono", "16000hz", "pcm16"]
            if clip.noise_suppression is True:
                path.append("device_noise_suppression")
            if use_denoiser:
                path.append("ffmpeg_light_denoise")
            return PreparedAudio(pcm, processing=tuple(path))
        except TimeoutError as error:
            raise AudioError("audio_timeout", "Audio processing took too long. Try a shorter recording.") from error
        finally:
            await terminate(process)
