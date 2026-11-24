"""Piper CLI adapter. Installation is explicit and owned by the consuming app.

One owned process per utterance makes cancellation stop inference, rather than
abandoning a thread. No server, downloads, device access, or chat-model selection.
"""
import asyncio
from collections.abc import AsyncIterator, Mapping
import io
from pathlib import Path
import tempfile
import wave

from miax.audio.clip import AudioClip
from miax.audio._process import isolated_environment, terminate
from ...errors import ProviderError
from ...providers.capabilities import Capabilities, ProviderModel, ProviderReceipt, SettingCapability, SettingValue
from ..contracts import capture_resources, checked_audio, fixed_receipt, speech_settings
from ..synthesis import VoiceProfile


class PiperProvider:
    def __init__(self, executable: Path, profiles: Mapping[str, VoiceProfile], *, module: bool = True,
                 command_prefix: tuple[str, ...] = (), isolate_environment: bool = False,
                 timeout: float = 120, max_seconds: int = 600):
        # module=True runs `executable -m piper` (a Python environment); False runs a standalone Piper executable.
        self.profiles = capture_resources(profiles)
        for profile in self.profiles.values():
            speech_settings({'voice': profile.id, 'speaker_id': profile.speaker_id,
                             'length_scale': profile.length_scale}, 'speech.speak')
        self.executable = executable
        self.module = module
        self.command_prefix = tuple(command_prefix)
        if any(not isinstance(value, str) or "\0" in value for value in self.command_prefix):
            raise ValueError("Piper command arguments must be strings without NUL characters.")
        self.isolate_environment = isolate_environment
        self.timeout = timeout
        self.max_seconds = max_seconds
        self._process: asyncio.subprocess.Process | None = None
        self._busy = False
        self._closed = False

    def available(self, profile: VoiceProfile) -> bool:
        return (not self._closed and self.executable.is_file() and profile.model.is_file()
                and Path(str(profile.model) + ".json").is_file())

    async def discover(self) -> tuple[ProviderModel, ...]:
        models = []
        for model, profile in self.profiles.items():
            if self.available(profile):
                models.append(ProviderModel(model, await self.capabilities(model)))
        return tuple(models)

    async def capabilities(self, model: str) -> Capabilities:
        profile = self.profiles.get(model)
        if profile is None or not self.available(profile):
            raise ProviderError('model_not_available', 'The configured Piper resources are unavailable.')
        return Capabilities({'speech.speak': 'supported'}, {
            'voice': SettingCapability('fixed', profile.id),
            'speaker_id': SettingCapability('fixed', profile.speaker_id),
            'length_scale': SettingCapability('fixed', profile.length_scale),
        }, {'streaming': 'unsupported'})

    async def synthesize(self, text: str, *, model: str,
                         settings: Mapping[str, SettingValue]) -> AsyncIterator[AudioClip | ProviderReceipt]:
        speech_settings(settings, 'speech.speak')
        capabilities = await self.capabilities(model)
        capabilities.check('speech.speak', settings)
        clip = checked_audio(await self.synthesize_clip(text, profile=self.profiles[model]))
        yield fixed_receipt(capabilities)
        yield clip

    async def synthesize_clip(self, text: str, *, profile: VoiceProfile) -> AudioClip:
        if not text.strip() or len(text) > 8000:
            raise ProviderError("invalid_speech_text", "Synthesis requires 1–8000 characters of text.")
        if profile.speaker_id < 0 or not .5 <= profile.length_scale <= 2:
            raise ProviderError("invalid_voice_profile", "Unsupported voice settings.")
        if not self.available(profile):
            raise ProviderError("synthesis_unavailable", "The configured Piper resources are unavailable.")
        if self._busy:
            raise ProviderError("synthesis_busy", "Piper is already synthesizing audio.")
        self._busy = True
        try:
            with tempfile.TemporaryDirectory(prefix="miax-synthesis-") as directory:
                output = Path(directory) / "speech.wav"
                try:
                    self._process = await asyncio.create_subprocess_exec(
                        str(self.executable.resolve()) if self.isolate_environment else str(self.executable),
                        *self.command_prefix, *(("-m", "piper") if self.module else ()), "--model", str(profile.model.resolve()),
                        "--speaker", str(profile.speaker_id), "--length-scale", str(profile.length_scale),
                        "--output-file", str(output), stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                        cwd=directory if self.isolate_environment else None,
                        env=isolated_environment(Path(directory)) if self.isolate_environment else None)
                    async with asyncio.timeout(self.timeout):
                        await self._process.communicate(text.encode("utf-8"))
                    if self._process.returncode or not output.is_file():
                        raise ProviderError("synthesis_failed", "Piper did not produce audio.")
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
                    raise ProviderError("synthesis_timeout", "Piper synthesis timed out.") from error
                except (OSError, ValueError, wave.Error, EOFError) as error:
                    raise ProviderError("synthesis_failed", "Piper failed to produce valid audio.") from error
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
