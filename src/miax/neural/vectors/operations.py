"""Text embeddings and native reranking on ordinary inference request handles."""

from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field

from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import InferenceReceipt, ProviderReceipt, SettingValue, capture_settings
from miax.neural.vectors.contracts import (
    EmbeddingVector, RankedDocument, supports_embeddings, supports_reranking,
)
from miax.neural.catalog.catalog import ResolvedModel
from miax.neural.operation import checked_settings, initial_receipt, reported_receipt, selection_receipt
from miax.neural.request import ReceiptUpdate


def _positive_integer_setting(settings: Mapping[str, SettingValue], name: str) -> None:
    if name in settings:
        value = settings[name]
        if type(value) is not int or value < 1:
            raise ProviderError('invalid_setting', f'Setting {name!r} must be a positive integer.')


def _texts(inputs: Sequence[str]) -> tuple[str, ...]:
    if isinstance(inputs, str):
        raise ValueError('Supply a nonempty sequence of nonempty text strings.')
    captured = tuple(inputs)
    if not captured or any(not isinstance(item, str) or not item.strip() for item in captured):
        raise ValueError('Supply a nonempty sequence of nonempty text strings.')
    return captured


@dataclass(frozen=True)
class TextEmbedding:
    connection: ModelConnection
    model: str
    inputs: Sequence[str]
    settings: Mapping[str, SettingValue] = field(default_factory=dict)
    selection: InferenceReceipt | None = None

    def __post_init__(self):
        object.__setattr__(self, 'inputs', _texts(self.inputs))
        object.__setattr__(self, 'settings', capture_settings(self.settings))
        _positive_integer_setting(self.settings, 'dimensions')

    @classmethod
    def from_selection(cls, selected: ResolvedModel, inputs: Sequence[str], *,
                       settings: Mapping[str, SettingValue] | None = None) -> 'TextEmbedding':
        return cls(selected.connection, selected.offering.provider_model, inputs, settings or {},
                   selection_receipt(selected))

    def initial_output(self) -> tuple[EmbeddingVector, ...]:
        return ()

    def accumulate(self, output: tuple[EmbeddingVector, ...], delta: EmbeddingVector) -> tuple[EmbeddingVector, ...]:
        return (*output, delta)

    async def run(self) -> AsyncGenerator[EmbeddingVector | ReceiptUpdate, None]:
        receipt = initial_receipt(self.connection, self.model, self.selection, self.settings)
        yield ReceiptUpdate(receipt)
        provider = self.connection.provider
        if not supports_embeddings(provider):
            raise ProviderError('capability_unsupported', 'This adapter does not support embeddings.')
        sent, receipt = checked_settings(await provider.capabilities(self.model), 'text.embed', self.settings, receipt)
        yield ReceiptUpdate(receipt)
        count, dimensions = 0, self.settings.get('dimensions')
        async with aclosing(provider.embed(self.inputs, model=self.model, settings=sent)) as events:
            async for event in events:
                if isinstance(event, ProviderReceipt):
                    receipt = reported_receipt(receipt, event)
                    yield ReceiptUpdate(receipt)
                elif isinstance(event, EmbeddingVector):
                    if (event.index != count or count >= len(self.inputs)
                            or dimensions is not None and len(event.values) != dimensions):
                        raise ProviderError('invalid_response', 'Embedding indexes or dimensions do not match the request.')
                    dimensions = len(event.values)
                    count += 1
                    yield event
                else:
                    raise ProviderError('invalid_response', 'The adapter returned an unexpected embedding event.')
        if count != len(self.inputs):
            raise ProviderError('response_incomplete', 'The adapter did not return one embedding per input.')


@dataclass(frozen=True)
class Reranking:
    connection: ModelConnection
    model: str
    query: str
    documents: Sequence[str]
    settings: Mapping[str, SettingValue] = field(default_factory=dict)
    selection: InferenceReceipt | None = None

    def __post_init__(self):
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError('A reranking query must be nonempty text.')
        object.__setattr__(self, 'documents', _texts(self.documents))
        object.__setattr__(self, 'settings', capture_settings(self.settings))
        _positive_integer_setting(self.settings, 'top_n')

    @classmethod
    def from_selection(cls, selected: ResolvedModel, query: str, documents: Sequence[str], *,
                       settings: Mapping[str, SettingValue] | None = None) -> 'Reranking':
        return cls(selected.connection, selected.offering.provider_model, query, documents, settings or {},
                   selection_receipt(selected))

    def initial_output(self) -> tuple[RankedDocument, ...]:
        return ()

    def accumulate(self, output: tuple[RankedDocument, ...], delta: RankedDocument) -> tuple[RankedDocument, ...]:
        return (*output, delta)

    async def run(self) -> AsyncGenerator[RankedDocument | ReceiptUpdate, None]:
        receipt = initial_receipt(self.connection, self.model, self.selection, self.settings)
        yield ReceiptUpdate(receipt)
        provider = self.connection.provider
        if not supports_reranking(provider):
            raise ProviderError('capability_unsupported', 'This adapter does not support native reranking.')
        sent, receipt = checked_settings(await provider.capabilities(self.model), 'text.rerank', self.settings, receipt)
        yield ReceiptUpdate(receipt)
        seen, previous = set(), None
        limit = self.settings.get('top_n', len(self.documents))
        assert isinstance(limit, int)
        async with aclosing(provider.rerank(self.query, self.documents, model=self.model, settings=sent)) as events:
            async for event in events:
                if isinstance(event, ProviderReceipt):
                    receipt = reported_receipt(receipt, event)
                    yield ReceiptUpdate(receipt)
                elif isinstance(event, RankedDocument):
                    if (event.index in seen or event.index >= len(self.documents)
                            or previous is not None and event.score > previous or len(seen) >= limit):
                        raise ProviderError('invalid_response', 'The adapter returned invalid reranking indexes/order.')
                    seen.add(event.index)
                    previous = event.score
                    yield event
                else:
                    raise ProviderError('invalid_response', 'The adapter returned an unexpected reranking event.')
        if len(seen) != min(limit, len(self.documents)):
            raise ProviderError('response_incomplete', 'The adapter did not return the requested reranking results.')
