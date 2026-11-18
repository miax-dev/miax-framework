"""Embedding and native reranking contracts and strict response validation."""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Protocol, TypeGuard

from .base import ModelProvider
from .errors import ProviderError
from .inference import DiscoveryProvider, ProviderReceipt, SettingValue, supports_discovery


def _number(value) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('A vector coordinate or relevance score must be finite.')
    return float(value)


@dataclass(frozen=True)
class EmbeddingVector:
    index: int
    values: tuple[float, ...]

    def __post_init__(self):
        if type(self.index) is not int or self.index < 0 or not self.values:
            raise ValueError('An embedding requires a nonnegative index and nonempty vector.')
        object.__setattr__(self, 'values', tuple(_number(value) for value in self.values))


@dataclass(frozen=True)
class RankedDocument:
    index: int
    score: float

    def __post_init__(self):
        if type(self.index) is not int or self.index < 0:
            raise ValueError('A ranked document requires a nonnegative input index.')
        object.__setattr__(self, 'score', _number(self.score))


class EmbeddingProvider(DiscoveryProvider, Protocol):
    def embed(self, inputs: Sequence[str], *, model: str, settings: Mapping[str, SettingValue]
              ) -> AsyncIterator[EmbeddingVector | ProviderReceipt]: ...


class RerankingProvider(DiscoveryProvider, Protocol):
    def rerank(self, query: str, documents: Sequence[str], *, model: str,
               settings: Mapping[str, SettingValue]) -> AsyncIterator[RankedDocument | ProviderReceipt]: ...


def supports_embeddings(provider: ModelProvider) -> TypeGuard[EmbeddingProvider]:
    return supports_discovery(provider) and callable(getattr(provider, 'embed', None))


def supports_reranking(provider: ModelProvider) -> TypeGuard[RerankingProvider]:
    return supports_discovery(provider) and callable(getattr(provider, 'rerank', None))


def vector_settings(settings: Mapping[str, SettingValue], operation: str) -> None:
    allowed = {'dimensions'} if operation == 'text.embed' else {'top_n'}
    for name, value in settings.items():
        if name not in allowed:
            raise ProviderError('setting_unsupported', f'The adapter cannot encode setting {name!r}.')
        if type(value) is not int or value < 1:
            raise ProviderError('invalid_setting', f'Setting {name!r} must be a positive integer.')


def embedding_vectors(entries, count: int, *, indexed: bool = True, key: str = 'embedding'
                      ) -> tuple[EmbeddingVector, ...]:
    try:
        if not isinstance(entries, list) or len(entries) != count:
            raise ValueError()
        vectors = tuple(EmbeddingVector(item['index'] if indexed else index, item[key])
                        for index, item in enumerate(entries))
        if {item.index for item in vectors} != set(range(count)) or len({len(item.values) for item in vectors}) != 1:
            raise ValueError()
        return tuple(sorted(vectors, key=lambda item: item.index))
    except (ValueError, KeyError, TypeError, OverflowError):
        raise ProviderError('invalid_response', 'The provider returned invalid embedding vectors.') from None


def ranking_results(entries, count: int, limit: int) -> tuple[RankedDocument, ...]:
    try:
        if not isinstance(entries, list) or len(entries) != min(count, limit):
            raise ValueError()
        results = tuple(RankedDocument(item['index'], item['relevance_score']) for item in entries)
        if (len({item.index for item in results}) != len(results)
                or any(item.index >= count for item in results)
                or any(left.score < right.score for left, right in zip(results, results[1:]))):
            raise ValueError()
        return results
    except (ValueError, KeyError, TypeError, OverflowError):
        raise ProviderError('invalid_response', 'The provider returned invalid reranking results.') from None
