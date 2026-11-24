"""Optional PyAV audio preparation in a host-configured worker."""

import asyncio
from collections.abc import Sequence
import math
import os
from pathlib import Path
import tempfile

from ._process import (
    OutputLimitExceeded, capture_worker_command, communicate_limited, isolated_environment, terminate,
)
from .clip import AudioClip, PreparedAudio
from .ffmpeg import AudioError, FFmpegAudioProcessor


class PyAVAudioProcessor:
    FORMATS = FFmpegAudioProcessor.FORMATS

    def __init__(self, command: Sequence[str], site: Path, *, max_bytes: int = 10 * 1024 * 1024,
                 max_seconds: int = 120, timeout: float = 20):
        self.command = capture_worker_command(command)
        self.site = Path(site)
        if (not self.site.is_absolute() or type(max_bytes) is not int or not 0 < max_bytes <= 64 * 1024 * 1024
                or type(max_seconds) is not int or not 0 < max_seconds <= 3600
                or type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("The provider environment or audio limits are invalid.")
        self.max_bytes, self.max_seconds, self.timeout = max_bytes, max_seconds, timeout

    @property
    def available(self) -> bool:
        executable = Path(self.command[0])
        return (executable.is_file() and os.access(executable, os.X_OK)
                and (self.site / "av").is_dir())

    async def prepare(self, clip: AudioClip, *, denoise: bool = True) -> PreparedAudio:
        media_type = clip.media_type.split(";", 1)[0].strip().lower()
        if media_type not in FFmpegAudioProcessor.FORMATS:
            raise AudioError("unsupported_audio", "This audio format is not supported.")
        if not clip.content:
            raise AudioError("empty_audio", "The recording is empty. Try recording again.")
        if len(clip.content) > self.max_bytes:
            raise AudioError("audio_too_large", "The recording exceeds the upload limit.")
        if not self.available:
            raise AudioError("audio_unavailable", "The configured PyAV audio runtime is unavailable.")
        use_denoiser = denoise and clip.noise_suppression is not True
        args = [*self.command, "audio", "--site", str(self.site.resolve()),
                "--format", FFmpegAudioProcessor.FORMATS[media_type],
                "--max-bytes", str(self.max_bytes), "--max-seconds", str(self.max_seconds)]
        if use_denoiser:
            args.append("--denoise")
        with tempfile.TemporaryDirectory(prefix="miax-audio-") as directory:
            try:
                process = await asyncio.create_subprocess_exec(
                    *args, cwd=directory, env=isolated_environment(Path(directory)),
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
            except OSError as error:
                raise AudioError("audio_unavailable", "The audio processor could not be started.") from error
            try:
                async with asyncio.timeout(self.timeout):
                    pcm = await communicate_limited(process, clip.content, self.max_seconds * 32000)
                if process.returncode == 4:
                    raise AudioError("audio_too_long", f"Recordings can be at most {self.max_seconds} seconds.")
                if process.returncode not in (0, 3):
                    raise AudioError("audio_unavailable", "The configured audio processor failed.")
                if process.returncode or not pcm or len(pcm) % 2:
                    raise AudioError("invalid_audio", "The recording could not be decoded.")
                path = ["decode", "mono", "16000hz", "pcm16", "pyav"]
                if clip.noise_suppression is True:
                    path.append("device_noise_suppression")
                if use_denoiser:
                    path.append("ffmpeg_light_denoise")
                return PreparedAudio(pcm, processing=tuple(path))
            except OutputLimitExceeded as error:
                raise AudioError("audio_too_long", f"Recordings can be at most {self.max_seconds} seconds.") from error
            except TimeoutError as error:
                raise AudioError("audio_timeout", "Audio processing took too long. Try a shorter recording.") from error
            finally:
                await terminate(process)
