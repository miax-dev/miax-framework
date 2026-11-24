"""Search backends: Brave Search API, DuckDuckGo HTML and model-native search."""

from collections.abc import Callable
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlparse

import httpx

from .search import SearchError, SearchHit, SearchResults

_USER_AGENT = 'Mozilla/5.0 (compatible; MIAX/0.1; +https://github.com/miax-dev)'


def _checked(response: httpx.Response, backend: str) -> httpx.Response:
    if response.status_code in {401, 403}:
        raise SearchError('search_auth', f'{backend} rejected the credentials or request.')
    if response.status_code == 429:
        raise SearchError('search_limit', f'{backend} rate limit reached.')
    if response.is_error:
        raise SearchError('search_failed', f'{backend} returned HTTP {response.status_code}.')
    return response


async def _send(client: httpx.AsyncClient, backend: str, request: Callable):
    try:
        return _checked(await request(), backend)
    except httpx.TimeoutException as error:
        raise SearchError('search_timeout', f'{backend} did not respond in time.') from error
    except httpx.RequestError as error:
        raise SearchError('search_unavailable', f'{backend} is unreachable.') from error


class BraveSearch:
    """Brave Search API. Needs a subscription token from api-dashboard.search.brave.com."""

    id = 'brave'
    endpoint = 'https://api.search.brave.com/res/v1/web/search'

    def __init__(self, client: httpx.AsyncClient, api_key: Callable[[], str | None] | str | None):
        self.client = client
        self._key = api_key

    @property
    def api_key(self) -> str | None:
        return self._key() if callable(self._key) else self._key

    def available(self) -> bool:
        return bool(self.api_key)

    async def search(self, query: str, *, limit: int) -> SearchResults:
        response = await _send(self.client, 'Brave Search', lambda: self.client.get(
            self.endpoint, params={'q': query, 'count': min(max(limit, 1), 20)}, timeout=20,
            headers={'Accept': 'application/json', 'X-Subscription-Token': self.api_key or ''}))
        try:
            items = response.json().get('web', {}).get('results', [])
        except (ValueError, AttributeError) as error:
            raise SearchError('invalid_response', 'Brave Search returned an unexpected response.') from error
        hits = tuple(SearchHit(item['url'], item.get('title', ''), item.get('description', ''))
                     for item in items if isinstance(item, dict) and isinstance(item.get('url'), str))
        return SearchResults(query, self.id, hits)


class _DuckDuckGoResults(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hits: list[dict] = []
        self._field: str | None = None
        self._ad = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        classes = (attributes.get('class') or '').split()
        if tag == 'div' and 'result' in classes:
            self._ad = 'result--ad' in classes
        if tag == 'a' and 'result__a' in classes and not self._ad:
            self.hits.append({'url': _target(attributes.get('href') or ''), 'title': '', 'snippet': ''})
            self._field = 'title'
        elif 'result__snippet' in classes and self.hits and not self._ad:
            self._field = 'snippet'

    def handle_endtag(self, tag):
        if tag in {'a', 'td', 'div'}:
            self._field = None

    def handle_data(self, data):
        if self._field and self.hits:
            self.hits[-1][self._field] += data


def _target(href: str) -> str:
    parsed = urlparse(href if '://' in href else 'https:' + href if href.startswith('//') else href)
    if parsed.path == '/l/' and 'uddg' in parse_qs(parsed.query):
        return parse_qs(parsed.query)['uddg'][0]
    return href


class DuckDuckGoSearch:
    """DuckDuckGo's HTML page. Needs no key; unofficial and may be rate limited."""

    id = 'duckduckgo'
    endpoint = 'https://html.duckduckgo.com/html/'

    def __init__(self, client: httpx.AsyncClient):
        self.client = client

    def available(self) -> bool:
        return True

    async def search(self, query: str, *, limit: int) -> SearchResults:
        response = await _send(self.client, 'DuckDuckGo', lambda: self.client.post(
            self.endpoint, data={'q': query}, timeout=20, follow_redirects=True,
            headers={'User-Agent': _USER_AGENT, 'Accept': 'text/html'}))
        if response.status_code == 202 or 'anomaly' in response.text[:4000].lower():
            raise SearchError('search_limit', 'DuckDuckGo is temporarily refusing automated searches.')
        parser = _DuckDuckGoResults()
        parser.feed(response.text)
        hits = tuple(SearchHit(item['url'], ' '.join(item['title'].split()), ' '.join(item['snippet'].split()))
                     for item in parser.hits if item['url'].startswith('http'))
        return SearchResults(query, self.id, hits[:limit])


class ModelNativeSearch:
    """Search performed by a model provider's own web search, when the selected model offers it.

    ``select`` returns the ``(provider, model)`` to use, or None when no
    suitable model is configured. A provider supports this by implementing
    ``web_search(query, *, model, limit)`` returning
    ``{'answer': str | None, 'sources': [{'url': str, 'title': str}]}``.
    """

    id = 'model-native'

    def __init__(self, select: Callable[[], tuple[object, str] | None]):
        self.select = select

    def available(self) -> bool:
        chosen = self.select()
        return chosen is not None and callable(getattr(chosen[0], 'web_search', None))

    async def search(self, query: str, *, limit: int) -> SearchResults:
        chosen = self.select()
        if chosen is None or not callable(getattr(chosen[0], 'web_search', None)):
            raise SearchError('search_unavailable', 'The selected model has no native web search.')
        provider, model = chosen
        try:
            found = await provider.web_search(query, model=model, limit=limit)
        except Exception as error:  # noqa: BLE001 - provider errors become search failures
            raise SearchError(getattr(error, 'code', 'search_failed'), str(error)) from error
        hits = tuple(SearchHit(item['url'], item.get('title') or '', item.get('snippet') or '')
                     for item in found.get('sources', ()) if isinstance(item.get('url'), str))
        return SearchResults(query, f'{self.id}:{model}', hits, found.get('answer') or None)
