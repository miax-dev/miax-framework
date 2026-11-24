"""Warm transcription worker using an explicitly selected pywhispercpp environment."""

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
import json
import math
import os
from pathlib import Path
import struct
import tempfile

from miax.audio._process import capture_worker_command, isolated_environment, terminate
from miax.audio.clip import PreparedAudio
from ...errors import ProviderError
from ...providers.capabilities import Capabilities, ProviderModel, ProviderReceipt, SettingCapability, SettingValue
from ..contracts import checked_transcript, fixed_receipt, speech_settings
from ..transcription import Transcript


class PyWhisperCppProvider:
    def __init__(self, command: Sequence[str], site: Path, model: Path, *, model_name: str,
                 language: str, max_seconds: int = 120, startup_timeout: float = 45, timeout: float = 120):
        self.command = capture_worker_command(command)
        self.site, self.model = Path(site), Path(model)
        if (not self.site.is_absolute() or not isinstance(model_name, str) or not model_name.strip()
                or not isinstance(language, str) or not language.strip()
                or type(max_seconds) is not int or not 0 < max_seconds <= 3600
                or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                       for value in (startup_timeout, timeout))):
            raise ValueError("The selected speech resources or limits are invalid.")
        self.model_name, self.language = model_name, language
        self.max_seconds, self.startup_timeout, self.timeout = max_seconds, startup_timeout, timeout
        self._process: asyncio.subprocess.Process | None = None
        self._directory: tempfile.TemporaryDirectory | None = None
        self._lock = asyncio.Lock()
        self._loading = False

    @property
    def available(self) -> bool:
        executable = Path(self.command[0])
        return (executable.is_file() and os.access(executable, os.X_OK)
                and (self.site / "pywhispercpp").is_dir() and self.model.is_file())

    @property
    def state(self) -> str:
        if self._loading:
            return "loading"
        if self._process and self._process.returncode is None:
            return "ready"
        return "available" if self.available else "not_setup"

    async def discover(self) -> tuple[ProviderModel, ...]:
        if not self.available:
            return ()
        return (ProviderModel(self.model_name, await self.capabilities(self.model_name)),)

    async def capabilities(self, model: str) -> Capabilities:
        if model != self.model_name or not self.available:
            raise ProviderError("model_not_available", "The configured Whisper resources are unavailable.")
        return Capabilities({"speech.transcribe": "supported"},
                            {"language": SettingCapability("fixed", self.language)},
                            {"streaming": "unsupported"})

    async def transcribe(self, audio: PreparedAudio, *, model: str,
                         settings: Mapping[str, SettingValue]) -> AsyncIterator[Transcript | ProviderReceipt]:
        speech_settings(settings, "speech.transcribe")
        capabilities = await self.capabilities(model)
        capabilities.check("speech.transcribe", settings)
        transcript = checked_transcript(await self.transcribe_clip(audio), language=self.language)
        yield fixed_receipt(capabilities)
        yield transcript

    async def _read_event(self) -> dict:
        if self._process is None or self._process.stdout is None:
            raise ValueError("The speech worker has no output pipe.")
        line = await self._process.stdout.readline()
        if not line:
            raise ValueError("The speech worker stopped without a response.")
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("The speech worker returned an invalid response.")
        return value

    async def _start(self) -> None:
        if self._process and self._process.returncode is None:
            return
        await self._stop()
        if not self.available:
            raise ProviderError("speech_unavailable", "The configured Whisper resources are unavailable.")
        self._loading = True
        self._directory = tempfile.TemporaryDirectory(prefix="miax-stt-")
        directory = Path(self._directory.name)
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self.command, "transcribe", "--site", str(self.site.resolve()),
                "--model", str(self.model.resolve()), "--language", self.language,
                "--max-seconds", str(self.max_seconds), cwd=directory, env=isolated_environment(directory),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL, limit=256 * 1024,
            )
            async with asyncio.timeout(self.startup_timeout):
                event = await self._read_event()
            if event == {"type": "error", "code": "unsupported_language"}:
                raise ProviderError("unsupported_language", "The selected model does not support this language.")
            if event != {"type": "ready"}:
                raise ValueError("The speech worker returned an invalid startup response.")
        except asyncio.CancelledError:
            await self._stop()
            raise
        except ProviderError:
            await self._stop()
            raise
        except (OSError, ValueError, TimeoutError) as error:
            await self._stop()
            raise ProviderError("speech_unavailable", "The selected speech worker could not start.") from error
        finally:
            self._loading = False

    async def transcribe_clip(self, audio: PreparedAudio, *, language: str | None = None) -> Transcript:
        if language is not None and language != self.language:
            raise ProviderError("unsupported_language", "The configured transcription language cannot be changed here.")
        if (not isinstance(audio, PreparedAudio) or audio.sample_rate != 16000
                or not isinstance(audio.pcm, bytes) or not audio.pcm or len(audio.pcm) % 2
                or len(audio.pcm) > self.max_seconds * 32000):
            raise ProviderError("invalid_audio", "Transcription requires bounded mono 16 kHz PCM16 audio.")
        async with self._lock:
            try:
                await self._start()
                if self._process is None or self._process.stdin is None:
                    raise ValueError("The speech worker has no input pipe.")
                async with asyncio.timeout(self.timeout):
                    self._process.stdin.write(struct.pack(">I", len(audio.pcm)))
                    self._process.stdin.write(audio.pcm)
                    await self._process.stdin.drain()
                    event = await self._read_event()
                if (set(event) != {"type", "text"} or event.get("type") != "result"
                        or not isinstance(event.get("text"), str) or len(event["text"]) > 16000):
                    raise ValueError("The speech worker returned an invalid transcription.")
                return Transcript(event["text"], self.language, self.model_name)
            except asyncio.CancelledError:
                await self._stop()
                raise
            except ProviderError:
                await self._stop()
                raise
            except TimeoutError as error:
                await self._stop()
                raise ProviderError("speech_timeout", "Local transcription timed out.") from error
            except (OSError, ValueError) as error:
                await self._stop()
                raise ProviderError("transcription_failed", "Local transcription failed. Try again.") from error

    async def _stop(self) -> None:
        if self._process:
            await terminate(self._process)
            self._process = None
        if self._directory:
            self._directory.cleanup()
            self._directory = None

    async def close(self) -> None:
        async with self._lock:
            await self._stop()
