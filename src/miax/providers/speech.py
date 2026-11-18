"""Speech provider contracts and adapters for host-owned local speech resources."""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Protocol, TypeGuard

from ..audio import AudioClip, PreparedAudio
from ..models import ModelInfo
from ..speech.transcription import Transcript, Transcriber, TranscriptionError
from ..speech.synthesis import Synthesizer, SynthesisError, VoiceProfile
from .base import ModelProvider
from .errors import ProviderError
from .inference import (
    AppliedSetting, Capabilities, DiscoveryProvider, ProviderModel, ProviderReceipt,
    SettingCapability, SettingValue, supports_discovery,
)


class TranscriptionProvider(DiscoveryProvider, Protocol):
    def transcribe(self, audio: PreparedAudio, *, model: str, settings: Mapping[str, SettingValue]
                   ) -> AsyncIterator[Transcript | ProviderReceipt]: ...


class SynthesisProvider(DiscoveryProvider, Protocol):
    def synthesize(self, text: str, *, model: str, settings: Mapping[str, SettingValue]
                   ) -> AsyncIterator[AudioClip | ProviderReceipt]: ...


def supports_transcription(provider: ModelProvider) -> TypeGuard[TranscriptionProvider]:
    return supports_discovery(provider) and callable(getattr(provider, 'transcribe', None))


def supports_synthesis(provider: ModelProvider) -> TypeGuard[SynthesisProvider]:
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


def _fixed_receipt(capabilities: Capabilities, *, model: str | None = None) -> ProviderReceipt:
    return ProviderReceipt(model=model, settings=tuple(
        AppliedSetting(name, None, None, capability.value, 'fixed')
        for name, capability in capabilities.settings.items()))


def _resources[Resource](resources: Mapping[str, Resource]) -> Mapping[str, Resource]:
    captured = dict(resources)
    if any(not isinstance(model, str) or not model.strip() for model in captured):
        raise ValueError('Configured speech model IDs must be nonempty strings.')
    return MappingProxyType(captured)


@dataclass(frozen=True)
class LocalTranscriptionProvider:
    transcribers: Mapping[str, Transcriber]
    language: str = 'en'

    def __post_init__(self):
        object.__setattr__(self, 'transcribers', _resources(self.transcribers))
        speech_settings({'language': self.language}, 'speech.transcribe')

    async def list_models(self) -> Sequence[ModelInfo]:
        return ()

    async def discover(self) -> Sequence[ProviderModel]:
        models = []
        for model, transcriber in self.transcribers.items():
            if transcriber.available:
                models.append(ProviderModel(model, await self.capabilities(model)))
        return tuple(models)

    async def capabilities(self, model: str) -> Capabilities:
        if model not in self.transcribers or not self.transcribers[model].available:
            raise ProviderError('model_not_available', 'The configured local transcription resources are unavailable.')
        return Capabilities({'speech.transcribe': 'supported'},
                            {'language': SettingCapability('fixed', self.language)}, {'streaming': 'unsupported'})

    async def transcribe(self, audio: PreparedAudio, *, model: str, settings: Mapping[str, SettingValue]
                         ) -> AsyncIterator[Transcript | ProviderReceipt]:
        speech_settings(settings, 'speech.transcribe')
        capabilities = await self.capabilities(model)
        capabilities.check('speech.transcribe', settings)
        try:
            result = checked_transcript(
                await self.transcribers[model].transcribe(audio, language=self.language), language=self.language)
        except TranscriptionError as error:
            raise ProviderError(error.code, 'Local transcription failed; check the configured speech resources.') from error
        yield _fixed_receipt(capabilities, model=result.model)
        yield result


@dataclass(frozen=True)
class LocalSynthesisProvider:
    synthesizer: Synthesizer
    profiles: Mapping[str, VoiceProfile]

    def __post_init__(self):
        object.__setattr__(self, 'profiles', _resources(self.profiles))
        for profile in self.profiles.values():
            speech_settings({'voice': profile.id, 'speaker_id': profile.speaker_id,
                             'length_scale': profile.length_scale}, 'speech.speak')

    async def list_models(self) -> Sequence[ModelInfo]:
        return ()

    async def discover(self) -> Sequence[ProviderModel]:
        models = []
        for model, profile in self.profiles.items():
            if self.synthesizer.available(profile):
                models.append(ProviderModel(model, await self.capabilities(model)))
        return tuple(models)

    async def capabilities(self, model: str) -> Capabilities:
        if model not in self.profiles or not self.synthesizer.available(self.profiles[model]):
            raise ProviderError('model_not_available', 'The configured local synthesis resources are unavailable.')
        profile = self.profiles[model]
        return Capabilities({'speech.speak': 'supported'}, {
            'voice': SettingCapability('fixed', profile.id),
            'speaker_id': SettingCapability('fixed', profile.speaker_id),
            'length_scale': SettingCapability('fixed', profile.length_scale),
        }, {'streaming': 'unsupported'})

    async def synthesize(self, text: str, *, model: str, settings: Mapping[str, SettingValue]
                         ) -> AsyncIterator[AudioClip | ProviderReceipt]:
        speech_settings(settings, 'speech.speak')
        capabilities = await self.capabilities(model)
        capabilities.check('speech.speak', settings)
        try:
            result = checked_audio(await self.synthesizer.synthesize(text, profile=self.profiles[model]))
        except SynthesisError as error:
            raise ProviderError(error.code, 'Local synthesis failed; check the configured speech resources.') from error
        # AudioClip has no model attestation; a configured profile is not one.
        yield _fixed_receipt(capabilities)
        yield result
