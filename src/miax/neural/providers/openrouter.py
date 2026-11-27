"""OpenRouter discovery and accounting over its compatible chat transport."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from types import MappingProxyType

from miax.neural.text.messages import Message, ToolSpec
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import AppliedSetting, Capabilities, Cost, ProviderModel, ProviderReceipt, SettingCapability, SettingValue, optional_text
from miax.neural.providers.openai_compatible import OpenAICompatibleProvider, catalog_properties

_PARAMETERS = {
    'temperature': 'temperature', 'top_p': 'top_p', 'max_output_tokens': 'max_tokens',
    'seed': 'seed', 'stop': 'stop', 'frequency_penalty': 'frequency_penalty', 'presence_penalty': 'presence_penalty',
}


@dataclass(frozen=True)
class OpenRouterProvider(OpenAICompatibleProvider):
    base_url: str = 'https://openrouter.ai/api/v1'
    models: tuple[str, ...] = ()
    upstream_provider: str | None = None
    quantization: str | None = None
    data_collection: str | None = None
    zero_data_retention: bool | None = None
    max_price: Mapping[str, str] = field(default_factory=dict)
    embedding_models: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, 'embedding_models', tuple(self.embedding_models))
        object.__setattr__(self, 'models', tuple(dict.fromkeys((*self.models, *self.embedding_models))))
        super().__post_init__()
        object.__setattr__(self, 'max_price', MappingProxyType(dict(self.max_price)))
        if self.data_collection not in {None, 'allow', 'deny'}:
            raise ValueError('data_collection must be allow or deny.')
        for value in self.max_price.values():
            try:
                amount = Decimal(value)
            except (InvalidOperation, TypeError, ValueError):
                raise ValueError('Maximum prices must be nonnegative decimal strings.') from None
            if not amount.is_finite() or amount < 0:
                raise ValueError('Maximum prices must be nonnegative decimal strings.')

    async def discover(self) -> Sequence[ProviderModel]:
        body = await self._request('/models')
        entries = body.get('data')
        if not isinstance(entries, list):
            raise ProviderError('invalid_response', 'OpenRouter returned an unexpected model list.')
        found = {}
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get('id'), str) or not entry['id']:
                raise ProviderError('invalid_response', 'OpenRouter returned an unexpected model list.')
            if self.models and entry['id'] not in self.models:
                continue
            architecture = entry.get('architecture') or {}
            parameters = entry.get('supported_parameters')
            if not isinstance(architecture, dict) or (parameters is not None and
                    (not isinstance(parameters, list) or any(not isinstance(item, str) for item in parameters))):
                raise ProviderError('invalid_response', 'OpenRouter returned invalid model capabilities.')
            outputs = architecture.get('output_modalities')
            text = 'supported' if isinstance(outputs, list) and 'text' in outputs else 'unknown'
            if isinstance(outputs, list) and 'text' not in outputs:
                text = 'unsupported'
            capabilities = Capabilities(
                operations={'text.generate': text},
                settings={name: SettingCapability(
                    'unknown' if parameters is None else 'configurable' if parameter in parameters else 'unsupported')
                    for name, parameter in _PARAMETERS.items()},
                features={'streaming': 'supported',
                          'tools': 'unknown' if parameters is None else 'supported' if 'tools' in parameters else 'unsupported'})
            # Only explicit upstream weight identity permits cross-provider matching.
            identity = optional_text(
                {'hugging_face_id': None if entry.get('hugging_face_id') == '' else entry.get('hugging_face_id')},
                'hugging_face_id')
            found[entry['id']] = ProviderModel(
                entry['id'], self.model_capabilities.get(entry['id'], capabilities), canonical_model=f'hf:{identity}' if identity else None,
                variant=self.quantization, original=None,
                aliases=tuple(value for value in (optional_text(entry, 'canonical_slug'),) if value),
                properties=catalog_properties(entry))
        if self.embedding_models:
            body = await self._request('/embeddings/models')
            entries = body.get('data')
            if not isinstance(entries, list):
                raise ProviderError('invalid_response', 'OpenRouter returned an unexpected embedding model list.')
            for entry in entries:
                if not isinstance(entry, dict) or not isinstance(entry.get('id'), str) or not entry['id']:
                    raise ProviderError('invalid_response', 'OpenRouter returned invalid embedding model metadata.')
                name = entry['id']
                if name in self.embedding_models and name not in found:
                    found[name] = ProviderModel(name, self.model_capabilities.get(name, Capabilities(
                        operations={'text.embed': 'supported', 'text.generate': 'unsupported'},
                        settings={'dimensions': SettingCapability('configurable')},
                        features={'streaming': 'unsupported'})))
        names = list(self.models) if self.models else list(found)
        return [found[name] for name in names if name in found]

    def _routing(self) -> dict[str, SettingValue | dict[str, str]]:
        # Disable the aggregator's implicit retry chain and parameter dropping.
        routing: dict[str, SettingValue | dict[str, str]] = {'allow_fallbacks': False, 'require_parameters': True}
        if self.upstream_provider:
            routing['only'] = (self.upstream_provider,)
        if self.quantization:
            routing['quantizations'] = (self.quantization,)
        if self.data_collection is not None:
            routing['data_collection'] = self.data_collection
        if self.zero_data_retention is not None:
            routing['zdr'] = self.zero_data_retention
        if self.max_price:
            routing['max_price'] = dict(self.max_price)
        return routing

    def _payload(self, messages: Sequence[Message], model: str, tools: Sequence[ToolSpec], stream: bool,
                 settings: Mapping[str, SettingValue] | None = None) -> dict:
        payload = super()._payload(messages, model, tools, stream, settings)
        payload['provider'] = self._routing()
        return payload

    def _vector_payload(self, model: str, settings: Mapping[str, SettingValue], operation: str) -> dict:
        return {**super()._vector_payload(model, settings, operation), 'provider': self._routing()}

    def _receipt(self, body: dict, previous: ProviderReceipt) -> ProviderReceipt:
        receipt = super()._receipt(body, previous)
        usage = body.get('usage') or {}
        if not isinstance(usage, dict):
            raise ProviderError('invalid_response', 'OpenRouter returned invalid usage accounting.')
        amount = usage.get('cost')
        cost = previous.cost
        if amount is not None:
            try:
                if isinstance(amount, bool):
                    raise ValueError()
                parsed = Decimal(str(amount))
                if not parsed.is_finite() or parsed < 0:
                    raise ValueError()
            except (InvalidOperation, ValueError):
                raise ProviderError('invalid_response', 'OpenRouter returned invalid cost accounting.') from None
            cost = Cost(parsed, 'openrouter_credits')
        routing = []
        for name, value in self._routing().items():
            if isinstance(value, dict):
                routing.extend(AppliedSetting(f'{name}.{key}', amount, amount) for key, amount in value.items())
            else:
                routing.append(AppliedSetting(name, value, value))
        return replace(receipt, provider=optional_text(body, 'provider') or previous.provider, cost=cost,
                       routing=tuple(routing))
