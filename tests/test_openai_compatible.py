import json
import unittest

import httpx

from miax.neural.providers.openai_compatible import OpenAICompatibleProvider
from miax.neural.text.messages import Message
from miax.neural.errors import ProviderError


async def complete(provider, messages, *, model):
    return ''.join([event async for event in provider.generate(messages, model=model, settings={}, stream=False)
                    if isinstance(event, str)])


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
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "API fixture reply"}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(client, "https://provider.example/v1", ("chat",), "synthetic-test-key")
            self.assertEqual([model.id for model in await provider.discover()], ["chat"])
            self.assertEqual(await complete(provider, [Message("system", "Instructions"), Message("user", "Hello")], model="chat"), "API fixture reply")
            with self.assertRaises(ProviderError):
                await complete(provider, [], model="embedding")
            self.assertNotIn("synthetic-test-key", repr(provider))
        self.assertEqual(len(calls), 2)

    async def test_empty_selection_publishes_the_catalog_without_a_cap(self):
        def handler(request):
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [
                    {"id": "writer", "supported_parameters": ["tools", "temperature"]},
                    {"id": "silent", "supported_parameters": ["temperature"]},
                    {"id": "painter", "architecture": {"output_modalities": ["image"]}},
                    {"id": "plain"},
                    *({"id": f"chat-{index}"} for index in range(100)),
                ]})
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "API fixture reply"}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(client, "https://provider.example/v1", ())
            found = {model.id: model for model in await provider.discover()}
            self.assertEqual(len(found), 104)
            self.assertEqual(found["writer"].capabilities.features["tools"], "supported")
            self.assertEqual(found["silent"].capabilities.features["tools"], "unsupported")
            self.assertEqual(found["painter"].capabilities.operations["text.generate"], "unsupported")
            self.assertEqual(found["plain"].capabilities.features["tools"], "supported")
            self.assertEqual(await complete(provider, [Message("user", "Hello")], model="plain"), "API fixture reply")
            self.assertEqual((await provider.capabilities("silent")).features["tools"], "unsupported")

    async def test_errors_never_echo_upstream_details_or_keys(self):
        for status, code in [(401, "provider_auth"), (403, "provider_auth"), (429, "provider_limit"), (500, "provider_error")]:
            with self.subTest(status=status):
                async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(status, text="secret diagnostic"))) as client:
                    with self.assertRaises(ProviderError) as caught:
                        await OpenAICompatibleProvider(client, "https://provider.example/v1", ("chat",)).discover()
                    self.assertEqual(caught.exception.code, code)
                    self.assertNotIn("secret diagnostic", str(caught.exception))

    async def test_invalid_catalog_and_response_fail_clearly(self):
        for body in [{}, {"data": [None]}, {"data": [{"id": None}]}]:
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))) as client:
                with self.assertRaises(ProviderError):
                    await OpenAICompatibleProvider(client, "https://provider.example/v1", ("chat",)).discover()
        for body in [{"choices": []}, {"choices": [{"message": []}]}, {"choices": [{"message": {"role": "assistant", "content": None}}]}]:
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))) as client:
                with self.assertRaises(ProviderError):
                    await complete(OpenAICompatibleProvider(client, "https://provider.example/v1", ("chat",)), [], model="chat")
