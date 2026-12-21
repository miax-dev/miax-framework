"""Web search contract and an ordered fallback chain of backends.

A backend turns a query into ranked hits. ``FallbackSearch`` tries backends in
order, skipping unavailable ones and moving on after failures, so new
backends can be added without changing the tools that use search.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
import logging
from typing import Protocol, runtime_checkable

log = logging.getLogger(__name__)


class SearchError(Exception):
    """A backend could not answer. ``code`` is stable; the message is for people."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str
    snippet: str = ''


@dataclass(frozen=True)
class SearchResults:
    query: str
    backend: str
    hits: tuple[SearchHit, ...]
    answer: str | None = None
    skipped: tuple[str, ...] = field(default=())


@runtime_checkable
class SearchBackend(Protocol):
    id: str

    def available(self) -> bool:
        """Whether the backend is configured enough to try (keys, models)."""
        ...

    async def search(self, query: str, *, limit: int) -> SearchResults: ...


class FallbackSearch:
    def __init__(self, backends: Sequence[SearchBackend]):
        self.backends = list(backends)

    def available(self) -> bool:
        return any(backend.available() for backend in self.backends)

    async def search(self, query: str, *, limit: int = 8) -> SearchResults:
        if not query.strip():
            raise SearchError('invalid_query', 'Search needs a non-empty query.')
        skipped: list[str] = []
        for backend in self.backends:
            if not backend.available():
                skipped.append(f'{backend.id}: not configured')
                continue
            try:
                results = await backend.search(query, limit=limit)
            except SearchError as error:
                log.info('Search backend %s failed (%s): %s', backend.id, error.code, error)
                skipped.append(f'{backend.id}: {error}')
                continue
            except Exception as error:  # noqa: BLE001 - a broken backend must not stop the chain
                log.exception('Search backend %s raised', backend.id,
                              extra={'event': 'web.search_backend_failed', 'attributes': {'backend': backend.id}})
                skipped.append(f'{backend.id}: {type(error).__name__}')
                continue
            if results.hits or results.answer:
                return SearchResults(results.query, results.backend, results.hits[:limit], results.answer,
                                     tuple(skipped))
            skipped.append(f'{backend.id}: no results')
        raise SearchError('search_unavailable', 'No search backend returned results. ' + '; '.join(skipped))
