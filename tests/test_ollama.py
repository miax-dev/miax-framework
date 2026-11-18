import json
import unittest

import httpx

from miax.neural.text.messages import Message
from miax.neural.errors import ProviderError
from miax.neural.providers.ollama import OllamaProvider


async def complete(provider, messages, *, model):
    return ''.join([event async for event in provider.generate(messages, model=model, settings={}, stream=False)
                    if isinstance(event, str)])


class OllamaTests(unittest.IsolatedAsyncioTestCase):
    async def test_discovery_filters_cloud_tags_and_aliases(self):
        entries = [
            {"name": "small", "size": 100}, {"name": "large", "size": 200},
            {"name": "remote:cloud", "size": 0}, {"name": "remote:large-cloud", "size": 0},
            {"name": "alias", "size": 1, "remote_model": "remote"},
            {"name": "other", "size": 1, "remote_host": "https://example.com"},
        ]
        async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"models": entries} if request.url.path == "/api/tags" else {"capabilities": ["completion"]}))) as client:
            self.assertEqual([model.id for model in await OllamaProvider(client).discover()], ["small", "large"])

    async def test_switching_models_and_forwarding_full_history(self):
        calls = []
        history = [Message("system", "Be helpful"), Message("user", "Hello")]

        def handler(request):
            calls.append(request.url.path)
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": name, "size": 100} for name in ["small", "large"]]})
            if request.url.path == "/api/show":
                return httpx.Response(200, json={"capabilities": ["completion"]})
            body = json.loads(request.content)
            self.assertEqual(body["messages"], [{"role": message.role, "content": message.content} for message in history])
            self.assertFalse(body["stream"])
            return httpx.Response(200, json={"done": True, "message": {"role": "assistant", "content": body["model"]}})

        async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
            provider = OllamaProvider(client)
            self.assertEqual(await complete(provider, history, model="small"), "small")
            self.assertEqual(await complete(provider, history, model="large"), "large")
        self.assertEqual(calls, ["/api/tags", "/api/show", "/api/chat"] * 2)

    async def test_missing_and_cloud_models_never_reach_generation(self):
        for selected, entries, details in [
            ("missing", [], {}), ("test:cloud", [], {}),
            ("alias", [{"name": "alias", "size": 100}], {"remote_host": "https://example.com"}),
            ("alias", [{"name": "alias", "size": 100}], {"remote_model": "cloud"}),
        ]:
            paths = []

            def handler(request):
                paths.append(request.url.path)
                return httpx.Response(200, json={"models": entries} if request.url.path == "/api/tags" else details)

            with self.subTest(model=selected):
                async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
                    with self.assertRaises(ProviderError) as result:
                        await complete(OllamaProvider(client), [Message("user", "Hello")], model=selected)
                self.assertEqual(result.exception.code, "model_not_available")
                self.assertNotIn("/api/chat", paths)

    async def test_removed_model_is_rejected_on_next_request(self):
        entries = [{"name": "test", "size": 100}]
        generations = []

        def handler(request):
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": entries})
            if request.url.path == "/api/show":
                return httpx.Response(200, json={"capabilities": ["completion"]})
            generations.append(request)
            return httpx.Response(200, json={"done": True, "message": {"role": "assistant", "content": "Reply"}})

        async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
            provider = OllamaProvider(client)
            await complete(provider, [Message("user", "Hello")], model="test")
            entries.clear()
            with self.assertRaises(ProviderError):
                await complete(provider, [Message("user", "Again")], model="test")
        self.assertEqual(len(generations), 1)

    async def test_invalid_model_catalogs_fail_clearly(self):
        for body in [{}, [], {"models": None}, {"models": [None]}, {"models": [{"name": "test", "size": -1}]}, {"models": [{"name": "test", "size": True}]}]:
            with self.subTest(body=body):
                async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))) as client:
                    with self.assertRaises(ProviderError) as result:
                        await OllamaProvider(client).discover()
                    self.assertEqual(result.exception.code, "invalid_response")

    async def test_provider_failures_are_safe_and_distinguishable(self):
        for error_type, code in [(httpx.ConnectError, "provider_unavailable"), (httpx.ReadTimeout, "provider_timeout")]:
            def handler(request):
                raise error_type("private transport detail", request=request)

            with self.subTest(code=code):
                async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
                    with self.assertRaises(ProviderError) as result:
                        await OllamaProvider(client).discover()
                    self.assertEqual(result.exception.code, code)
                    self.assertNotIn("private transport detail", str(result.exception))
        for status, code in [(429, "provider_busy"), (500, "provider_error")]:
            with self.subTest(status=status):
                async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(lambda request: httpx.Response(status, text="private upstream detail"))) as client:
                    with self.assertRaises(ProviderError) as result:
                        await OllamaProvider(client).discover()
                    self.assertEqual(result.exception.code, code)
                    self.assertNotIn("private upstream detail", str(result.exception))

    async def test_embedding_model_does_not_reach_generation(self):
        paths = []

        def handler(request):
            paths.append(request.url.path)
            return httpx.Response(200, json={"models": [{"name": "embed", "size": 100}]} if request.url.path == "/api/tags" else {"capabilities": ["embedding"]})

        async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
            with self.assertRaises(ProviderError) as result:
                await complete(OllamaProvider(client), [Message("user", "Hello")], model="embed")
        self.assertEqual(result.exception.code, "model_not_supported")
        self.assertNotIn("/api/chat", paths)

    async def test_bad_generation_and_disappearance_after_discovery(self):
        for status, body, code in [(200, {}, "invalid_response"), (200, {"message": {"role": "user", "content": "bad"}}, "invalid_response"), (404, {}, "model_not_available")]:
            def handler(request):
                if request.url.path == "/api/tags":
                    return httpx.Response(200, json={"models": [{"name": "test", "size": 100}]})
                if request.url.path == "/api/show":
                    return httpx.Response(200, json={"capabilities": ["completion"]})
                return httpx.Response(status, json=body)

            with self.subTest(code=code):
                async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
                    with self.assertRaises(ProviderError) as result:
                        await complete(OllamaProvider(client), [Message("user", "Hello")], model="test")
                    self.assertEqual(result.exception.code, code)


if __name__ == "__main__":
    unittest.main()
