"""Provider-neutral capability, discovery and inference evidence contracts."""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
import math
from types import MappingProxyType
from typing import Literal, Protocol, TypeGuard

from miax.neural.text.messages import Message, ToolCall, ToolSpec
from miax.neural.errors import ProviderError

type Support = Literal['supported', 'unsupported', 'unknown']
type SettingState = Literal['configurable', 'fixed', 'unsupported', 'unknown']
type SettingValue = str | int | float | bool | tuple[str, ...] | None


@dataclass(frozen=True)
class SettingCapability:
    state: SettingState
    value: SettingValue = None

    def __post_init__(self):
        if self.state not in {'configurable', 'fixed', 'unsupported', 'unknown'}:
            raise ValueError('Unknown setting capability state.')


@dataclass(frozen=True)
class Capabilities:
    operations: Mapping[str, Support] = field(default_factory=dict)
    settings: Mapping[str, SettingCapability] = field(default_factory=dict)
    features: Mapping[str, Support] = field(default_factory=dict)

    def __post_init__(self):
        if any(value not in {'supported', 'unsupported', 'unknown'}
               for value in (*self.operations.values(), *self.features.values())):
            raise ValueError('Unknown capability support state.')
        for name in ('operations', 'settings', 'features'):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def check(self, operation: str, settings: Mapping[str, SettingValue], *, features: Sequence[str] = ()) -> None:
        for name, support in [(operation, self.operations.get(operation, 'unknown')),
                              *((name, self.features.get(name, 'unknown')) for name in features)]:
            if support != 'supported':
                raise ProviderError('capability_' + support,
                                    f'The selected offering reports {name!r} as {support}.')
        for name, value in settings.items():
            capability = self.settings.get(name, SettingCapability('unknown'))
            if capability.state == 'fixed' and capability.value == value:
                continue
            if capability.state != 'configurable':
                raise ProviderError('setting_' + capability.state,
                                    f'Setting {name!r} is {capability.state}; the requested value cannot be applied.')


def capture_settings(settings: Mapping[str, SettingValue]) -> Mapping[str, SettingValue]:
    result = dict(settings)
    for name, value in result.items():
        if not isinstance(name, str) or not name:
            raise ValueError('Setting names must be nonempty strings.')
        if value is not None and not isinstance(value, (str, int, float, bool, tuple)):
            raise ValueError(f'Unsupported value for setting {name!r}.')
        if isinstance(value, tuple) and any(not isinstance(item, str) for item in value):
            raise ValueError(f'Setting {name!r} requires a tuple of strings.')
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'Setting {name!r} must be finite.')
    return MappingProxyType(result)


@dataclass(frozen=True)
class ProviderModel:
    id: str
    capabilities: Capabilities = field(default_factory=Capabilities)
    canonical_model: str | None = None
    family: str | None = None
    variant: str | None = None
    original: bool | None = None
    aliases: tuple[str, ...] = ()
    properties: Mapping[str, SettingValue] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, 'aliases', tuple(self.aliases))
        object.__setattr__(self, 'properties', capture_settings(self.properties))


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class Cost:
    amount: Decimal | None = None
    currency: str | None = None


@dataclass(frozen=True)
class AppliedSetting:
    name: str
    requested: SettingValue
    sent: SettingValue
    applied: SettingValue = None
    evidence: Literal['unconfirmed', 'provider_reported', 'fixed'] = 'unconfirmed'


@dataclass(frozen=True)
class ProviderReceipt:
    """Only provider-reported identity and accounting; absent values stay unknown."""

    model: str | None = None
    variant: str | None = None
    provider: str | None = None
    request_id: str | None = None
    settings: tuple[AppliedSetting, ...] = ()
    usage: Usage = field(default_factory=Usage)
    cost: Cost = field(default_factory=Cost)
    finish_reason: str | None = None
    routing: tuple[AppliedSetting, ...] = ()


@dataclass(frozen=True)
class InferenceReceipt:
    """Captured selection plus provider evidence; catalog IDs are not attestation."""

    connection_id: str
    provider_kind: str
    requested_model: str
    offering_id: str | None = None
    model_id: str | None = None
    variant_id: str | None = None
    provider: ProviderReceipt = field(default_factory=ProviderReceipt)
    requested_reference: str | None = None
    allowed_providers: tuple[str, ...] = ()
    selection_notes: tuple[str, ...] = ()
    requirements: tuple[tuple[str, SettingValue], ...] = ()


type GenerationEvent = str | ToolCall | ProviderReceipt


class DiscoveryProvider(Protocol):
    async def discover(self) -> Sequence[ProviderModel]: ...
    async def capabilities(self, model: str) -> Capabilities: ...


class InferenceProvider(DiscoveryProvider, Protocol):
    def generate(self, messages: Sequence[Message], *, model: str, tools: Sequence[ToolSpec] = (),
                 settings: Mapping[str, SettingValue], stream: bool = True) -> AsyncIterator[GenerationEvent]: ...


def supports_discovery(provider: object) -> TypeGuard[DiscoveryProvider]:
    return all(callable(getattr(provider, name, None)) for name in ('discover', 'capabilities'))


def supports_inference(provider: object) -> TypeGuard[InferenceProvider]:
    return supports_discovery(provider) and callable(getattr(provider, 'generate', None))


def token_count(value) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ProviderError('invalid_response', 'The provider returned invalid token accounting.')
    return value


def usage_from_openai(body: dict) -> Usage:
    usage = body.get('usage')
    if usage is None:
        return Usage()
    if not isinstance(usage, dict):
        raise ProviderError('invalid_response', 'The provider returned invalid usage accounting.')
    prompt_details = usage.get('prompt_tokens_details') or {}
    completion_details = usage.get('completion_tokens_details') or {}
    if not isinstance(prompt_details, dict) or not isinstance(completion_details, dict):
        raise ProviderError('invalid_response', 'The provider returned invalid usage accounting.')
    return Usage(token_count(usage.get('prompt_tokens')), token_count(usage.get('completion_tokens')),
                 token_count(usage.get('total_tokens')), token_count(prompt_details.get('cached_tokens')),
                 token_count(completion_details.get('reasoning_tokens')))


def optional_text(body: dict, key: str) -> str | None:
    value = body.get(key)
    if value is not None and (not isinstance(value, str) or not value):
        raise ProviderError('invalid_response', 'The provider returned invalid response metadata.')
    return value


def validate_text_settings(settings: Mapping[str, SettingValue]) -> None:
    for name, value in settings.items():
        if name in {'max_output_tokens', 'top_k'}:
            valid = type(value) is int and value > 0
        elif name == 'seed':
            valid = type(value) is int
        elif name == 'stop':
            valid = isinstance(value, tuple) and bool(value) and all(isinstance(item, str) and item for item in value)
        elif name in {'temperature', 'top_p', 'frequency_penalty', 'presence_penalty'}:
            valid = type(value) in (int, float) and math.isfinite(value)
            if valid:
                valid = (0 <= value <= 1 if name == 'top_p' else
                         -2 <= value <= 2 if name.endswith('_penalty') else value >= 0)
        else:
            raise ProviderError('setting_unsupported', f'The adapter cannot encode setting {name!r}.')
        if not valid:
            raise ProviderError('invalid_setting', f'Setting {name!r} has an invalid value.')
