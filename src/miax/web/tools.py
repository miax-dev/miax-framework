"""Web tools for agents: search the web and read pages."""

import json
from urllib.parse import urlparse

import httpx

from miax.tools.engine import NativeTools, ToolHints, ToolResult

from .html import html_text
from .search import FallbackSearch, SearchError

MAX_DOWNLOAD = 5_000_000
MAX_PAGE = 12000
_TEXTUAL = ('text/', 'application/json', 'application/xml', 'application/xhtml', 'application/javascript',
            'application/x-yaml', 'application/yaml', 'application/toml')
_USER_AGENT = 'Mozilla/5.0 (compatible; MIAX/0.1; +https://github.com/miax-dev)'


def web_tools(search: FallbackSearch, client: httpx.AsyncClient, *, id: str = 'miax.web') -> NativeTools:
    tools = NativeTools(id)

    @tools.tool('web_search', 'Search the web. Returns ranked links with snippets; read pages with fetch_url.',
                {'type': 'object', 'additionalProperties': False, 'required': ['query'], 'properties': {
                    'query': {'type': 'string'}, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 20}}},
                hints=ToolHints(read_only=True, open_world=True))
    async def web_search(query: str, limit: int = 8):
        try:
            results = await search.search(query, limit=limit)
        except SearchError as error:
            return ToolResult(str(error), True, 'unavailable' if error.code == 'search_unavailable' else 'failed')
        return {'query': results.query, 'backend': results.backend, 'answer': results.answer,
                'results': [{'url': hit.url, 'title': hit.title, 'snippet': hit.snippet} for hit in results.hits],
                'fallbacks': list(results.skipped) or None}

    @tools.tool('fetch_url', 'Read a web page or text file from a URL as readable text, in pages. '
                'Use run_command with curl to download binary files.',
                {'type': 'object', 'additionalProperties': False, 'required': ['url'], 'properties': {
                    'url': {'type': 'string'},
                    'offset': {'type': 'integer', 'minimum': 0, 'description': 'Character offset to continue from.'},
                    'raw': {'type': 'boolean', 'description': 'Return HTML source instead of readable text.'}}},
                hints=ToolHints(read_only=True, open_world=True))
    async def fetch_url(url: str, offset: int = 0, raw: bool = False):
        if urlparse(url).scheme not in {'http', 'https'}:
            return ToolResult('Only http and https URLs can be fetched.', True)
        try:
            async with client.stream('GET', url, follow_redirects=True, timeout=30,
                                     headers={'User-Agent': _USER_AGENT}) as response:
                media = response.headers.get('content-type', '').split(';')[0].strip().lower()
                if media and not media.startswith(_TEXTUAL):
                    return {'url': str(response.url), 'status': response.status_code, 'content_type': media,
                            'content': None, 'note': 'Not a text document; download it with run_command and curl.'}
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_DOWNLOAD:
                        break
                encoding = response.encoding or 'utf-8'
                final, status = str(response.url), response.status_code
        except httpx.TimeoutException:
            return ToolResult(f'{url} did not respond in time.', True, 'timed_out')
        except httpx.RequestError as error:
            return ToolResult(f'{url} could not be fetched: {type(error).__name__}.', True, 'unavailable')
        text = bytes(body).decode(encoding, errors='replace')
        title = None
        if not raw and ('html' in media or text.lstrip()[:15].lower().startswith(('<!doctype html', '<html'))):
            title, text = html_text(text)
        elif media == 'application/json' and not raw:
            try:
                text = json.dumps(json.loads(text), indent=1, ensure_ascii=False)
            except ValueError:
                pass
        page = text[offset:offset + MAX_PAGE]
        following = offset + len(page)
        return {'url': final, 'status': status, 'title': title, 'content': page, 'total_chars': len(text),
                'next_offset': following if following < len(text) else None,
                'truncated_download': len(body) > MAX_DOWNLOAD}

    return tools
