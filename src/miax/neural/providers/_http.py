"""Safe HTTP errors and SSE framing shared by inference transports."""

import httpx

from miax.neural.errors import ProviderError


def check_status(response: httpx.Response) -> None:
    if response.is_redirect:
        raise ProviderError('provider_redirect', 'The configured provider endpoint returned a redirect.')
    if response.status_code in {401, 403}:
        raise ProviderError('provider_auth', 'Provider authentication failed.')
    if response.status_code == 429:
        raise ProviderError('provider_limit', "The provider's usage limit has been reached.")
    if response.status_code == 404:
        raise ProviderError('model_not_available', 'The selected model or endpoint is unavailable.')
    if response.is_error:
        raise ProviderError('provider_error', 'The provider could not complete the request.')


async def sse_data(response: httpx.Response):
    data = []
    async for line in response.aiter_lines():
        if line.startswith('data:'):
            data.append(line[5:].lstrip(' '))
        elif not line and data:
            event, data = '\n'.join(data), []
            yield event
