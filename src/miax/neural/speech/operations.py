"""Independent transcription and synthesis operations; no device or live-voice ownership."""

from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from dataclasses import dataclass, field

from miax.audio import AudioClip, PreparedAudio
from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import InferenceReceipt, ProviderReceipt, SettingValue, capture_settings
from miax.neural.speech.contracts import (
    checked_audio, checked_transcript, supports_synthesis, supports_transcription,
)
from miax.neural.speech.transcription import Transcript
from miax.neural.catalog.catalog import ResolvedModel
from miax.neural.operation import checked_settings, initial_receipt, reported_receipt, selection_receipt
from miax.neural.request import ReceiptUpdate


@dataclass(frozen=True)
class SpeechTranscription:
    connection: ModelConnection
    model: str
    audio: PreparedAudio
    settings: Mapping[str, SettingValue] = field(default_factory=dict)
    selection: InferenceReceipt | None = None

    def __post_init__(self):
        audio = self.audio
        if (not isinstance(audio, PreparedAudio) or not isinstance(audio.pcm, bytes)
                or not audio.pcm or len(audio.pcm) % 2
                or type(audio.sample_rate) is not int or audio.sample_rate <= 0):
            raise ValueError('Supply nonempty prepared mono PCM16 audio with a positive sample rate.')
        processing = tuple(audio.processing)
        if any(not isinstance(item, str) or not item for item in processing):
            raise ValueError('Audio processing evidence must contain nonempty strings.')
        object.__setattr__(self, 'audio', PreparedAudio(audio.pcm, audio.sample_rate, processing))
        object.__setattr__(self, 'settings', capture_settings(self.settings))
        if 'language' in self.settings:
            language = self.settings['language']
            if not isinstance(language, str) or not language.strip():
                raise ProviderError('invalid_setting', "Setting 'language' has an invalid value.")

    @classmethod
    def from_selection(cls, selected: ResolvedModel, audio: PreparedAudio, *,
                       settings: Mapping[str, SettingValue] | None = None) -> 'SpeechTranscription':
        return cls(selected.connection, selected.offering.provider_model, audio, settings or {},
                   selection_receipt(selected))

    def initial_output(self) -> Transcript | None:
        return None

    def accumulate(self, output: Transcript | None, delta: Transcript) -> Transcript:
        return delta

    async def run(self) -> AsyncGenerator[Transcript | ReceiptUpdate, None]:
        receipt = initial_receipt(self.connection, self.model, self.selection, self.settings)
        yield ReceiptUpdate(receipt)
        provider = self.connection.provider
        if not supports_transcription(provider):
            raise ProviderError('capability_unsupported', 'This adapter does not support transcription.')
        sent, receipt = checked_settings(
            await provider.capabilities(self.model), 'speech.transcribe', self.settings, receipt)
        yield ReceiptUpdate(receipt)
        complete = False
        async with aclosing(provider.transcribe(self.audio, model=self.model, settings=sent)) as events:
            async for event in events:
                if isinstance(event, ProviderReceipt):
                    receipt = reported_receipt(receipt, event)
                    yield ReceiptUpdate(receipt)
                else:
                    language = self.settings.get('language')
                    checked_transcript(event, language=language if isinstance(language, str) else None)
                    if complete:
                        raise ProviderError('invalid_response', 'The speech adapter returned duplicate transcripts.')
                    complete = True
                    yield event
        if not complete:
            raise ProviderError('response_incomplete', 'The speech adapter did not return a final transcript.')


@dataclass(frozen=True)
class SpeechSynthesis:
    connection: ModelConnection
    model: str
    text: str
    settings: Mapping[str, SettingValue] = field(default_factory=dict)
    selection: InferenceReceipt | None = None

    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError('Speech synthesis requires nonempty text.')
        object.__setattr__(self, 'settings', capture_settings(self.settings))

    @classmethod
    def from_selection(cls, selected: ResolvedModel, text: str, *,
                       settings: Mapping[str, SettingValue] | None = None) -> 'SpeechSynthesis':
        return cls(selected.connection, selected.offering.provider_model, text, settings or {},
                   selection_receipt(selected))

    def initial_output(self) -> AudioClip | None:
        return None

    def accumulate(self, output: AudioClip | None, delta: AudioClip) -> AudioClip:
        return delta

    async def run(self) -> AsyncGenerator[AudioClip | ReceiptUpdate, None]:
        receipt = initial_receipt(self.connection, self.model, self.selection, self.settings)
        yield ReceiptUpdate(receipt)
        provider = self.connection.provider
        if not supports_synthesis(provider):
            raise ProviderError('capability_unsupported', 'This adapter does not support synthesis.')
        sent, receipt = checked_settings(
            await provider.capabilities(self.model), 'speech.speak', self.settings, receipt)
        yield ReceiptUpdate(receipt)
        complete = False
        async with aclosing(provider.synthesize(self.text, model=self.model, settings=sent)) as events:
            async for event in events:
                if isinstance(event, ProviderReceipt):
                    receipt = reported_receipt(receipt, event)
                    yield ReceiptUpdate(receipt)
                else:
                    checked_audio(event)
                    if complete:
                        raise ProviderError('invalid_response', 'The speech adapter returned duplicate audio clips.')
                    complete = True
                    yield event
        if not complete:
            raise ProviderError('response_incomplete', 'The speech adapter did not return a final audio clip.')
