"""Speech provider contracts and shared validation."""

from collections.abc import AsyncIterator, Mapping
import math
from types import MappingProxyType
from typing import Protocol, TypeGuard

from miax.audio import AudioClip, PreparedAudio
from miax.neural.speech.transcription import Transcript
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import (
    AppliedSetting, Capabilities, DiscoveryProvider, ProviderReceipt,
    SettingValue, supports_discovery,
)


class TranscriptionProvider(DiscoveryProvider, Protocol):
    def transcribe(self, audio: PreparedAudio, *, model: str, settings: Mapping[str, SettingValue]
                   ) -> AsyncIterator[Transcript | ProviderReceipt]: ...


class SynthesisProvider(DiscoveryProvider, Protocol):
    def synthesize(self, text: str, *, model: str, settings: Mapping[str, SettingValue]
                   ) -> AsyncIterator[AudioClip | ProviderReceipt]: ...


def supports_transcription(provider: object) -> TypeGuard[TranscriptionProvider]:
    return supports_discovery(provider) and callable(getattr(provider, 'transcribe', None))


def supports_synthesis(provider: object) -> TypeGuard[SynthesisProvider]:
    return supports_discovery(provider) and callable(getattr(provider, 'synthesize', None))


def speech_settings(settings: Mapping[str, SettingValue], operation: str) -> None:
    allowed = {'language'} if operation == 'speech.transcribe' else {'voice', 'speaker_id', 'length_scale'}
    for name, value in settings.items():
        if name not in allowed:
            raise ProviderError('setting_unsupported', f'The speech adapter cannot encode setting {name!r}.')
        valid = (isinstance(value, str) and bool(value.strip()) if name in {'language', 'voice'} else
                 type(value) is int and value >= 0 if name == 'speaker_id' else
                 type(value) in (int, float) and math.isfinite(value) and value > 0)
        if not valid:
            raise ProviderError('invalid_setting', f'Setting {name!r} has an invalid value.')


def checked_transcript(value: object, *, language: str | None = None) -> Transcript:
    if (not isinstance(value, Transcript) or not isinstance(value.text, str)
            or not isinstance(value.language, str) or not value.language.strip()
            or not isinstance(value.model, str) or not value.model.strip()
            or language is not None and value.language != language):
        raise ProviderError('invalid_response', 'The speech adapter returned an invalid transcript or language.')
    return value


def checked_audio(value: object) -> AudioClip:
    if (not isinstance(value, AudioClip) or not isinstance(value.content, bytes) or not value.content
            or not isinstance(value.media_type, str) or not value.media_type.startswith('audio/')
            or value.noise_suppression is not None and type(value.noise_suppression) is not bool):
        raise ProviderError('invalid_response', 'The speech adapter returned invalid audio.')
    return value


def fixed_receipt(capabilities: Capabilities, *, model: str | None = None) -> ProviderReceipt:
    return ProviderReceipt(model=model, settings=tuple(
        AppliedSetting(name, None, None, capability.value, 'fixed')
        for name, capability in capabilities.settings.items()))


def capture_resources[Resource](resources: Mapping[str, Resource]) -> Mapping[str, Resource]:
    captured = dict(resources)
    if any(not isinstance(model, str) or not model.strip() for model in captured):
        raise ValueError('Configured speech model IDs must be nonempty strings.')
    return MappingProxyType(captured)
