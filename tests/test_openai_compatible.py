import json
import unittest

import httpx

from miax.providers.openai_compatible import OpenAICompatibleProvider
from miax.messages import Message
from miax.providers.errors import ProviderError
from miax.models import ModelInfo


class OpenAICompatibleProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_catalog_allowlist_full_history_and_auth_are_connection_scoped(self):
        calls = []
        def handler(request):
            calls.append(request)
            self.assertEqual(request.headers["authorization"], "Bearer synthetic-test-key")
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "chat"}, {"id": "embedding"}]})
            body = json.loads(request.content)
            self.assertEqual(body, {"model": "chat", "messages": [{"role": "system", "content": "Instructions"}, {"role": "user", "content": "Hello"}], "stream": False})
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "API fixture reply"}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(client, "https://provider.example/v1", ("chat",), "synthetic-test-key")
            self.assertEqual(await provider.list_models(), [ModelInfo("chat")])
            self.assertEqual(await provider.complete([Message("system", "Instructions"), Message("user", "Hello")], model="chat"), "API fixture reply")
            with self.assertRaises(ProviderError):
                await provider.complete([], model="embedding")
            self.assertNotIn("synthetic-test-key", repr(provider))
        self.assertEqual(len(calls), 2)

    async def test_errors_never_echo_upstream_details_or_keys(self):
        for status, code in [(401, "provider_auth"), (403, "provider_auth"), (429, "provider_limit"), (500, "provider_error")]:
            with self.subTest(status=status):
                async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(status, text="secret diagnostic"))) as client:
                    with self.assertRaises(ProviderError) as caught:
                        await OpenAICompatibleProvider(client, "https://provider.example/v1", ("chat",)).list_models()
                    self.assertEqual(caught.exception.code, code)
                    self.assertNotIn("secret diagnostic", str(caught.exception))

    async def test_invalid_catalog_and_response_fail_clearly(self):
        for body in [{}, {"data": [None]}, {"data": [{"id": None}]}]:
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))) as client:
                with self.assertRaises(ProviderError):
                    await OpenAICompatibleProvider(client, "https://provider.example/v1", ("chat",)).list_models()
        for body in [{"choices": []}, {"choices": [{"message": []}]}, {"choices": [{"message": {"role": "assistant", "content": None}}]}]:
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))) as client:
                with self.assertRaises(ProviderError):
                    await OpenAICompatibleProvider(client, "https://provider.example/v1", ("chat",)).complete([], model="chat")
