import unittest

import httpx

from miax.conversation import Message, ModelError
from miax.ollama import OllamaModel


class OllamaTests(unittest.IsolatedAsyncioTestCase):
    async def test_uses_configured_model_full_history_and_complete_response(self):
        import json

        history = [Message("system", "Be helpful"), Message("user", "Hello")]

        def handler(request):
            self.assertEqual(request.url.path, "/api/chat")
            self.assertEqual(json.loads(request.content), {
                "model": "local-test",
                "messages": [{"role": message.role, "content": message.content} for message in history],
                "stream": False,
            })
            return httpx.Response(200, json={"message": {"role": "assistant", "content": "Hello back"}})

        async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
            self.assertEqual(await OllamaModel(client, "local-test").complete(history), "Hello back")

    async def test_provider_failures_are_reported_without_upstream_details(self):
        cases = [(404, "model_not_found", 503), (429, "model_busy", 503), (500, "model_failed", 502)]
        for upstream_status, code, api_status in cases:
            with self.subTest(status=upstream_status):
                transport = httpx.MockTransport(lambda request: httpx.Response(upstream_status, text="private upstream details"))
                async with httpx.AsyncClient(base_url="http://localhost", transport=transport) as client:
                    with self.assertRaises(ModelError) as result:
                        await OllamaModel(client, "test").complete([Message("user", "Hello")])
                self.assertEqual(result.exception.code, code)
                self.assertEqual(result.exception.status, api_status)
                self.assertNotIn("private upstream", str(result.exception))

    async def test_malformed_responses_are_errors(self):
        for body in [{}, {"message": {"role": "assistant", "content": 5}}, {"message": None}, {"message": {"role": "user", "content": "wrong role"}}]:
            with self.subTest(body=body):
                async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))) as client:
                    with self.assertRaises(ModelError) as result:
                        await OllamaModel(client, "test").complete([Message("user", "Hello")])
                    self.assertEqual(result.exception.code, "invalid_response")

    async def test_connection_and_timeout_errors(self):
        for error_type, code in [(httpx.ConnectError, "model_unavailable"), (httpx.ReadTimeout, "model_timeout")]:
            def handler(request):
                raise error_type("test transport failure", request=request)

            with self.subTest(error=code):
                async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
                    with self.assertRaises(ModelError) as result:
                        await OllamaModel(client, "test").complete([Message("user", "Hello")])
                self.assertEqual(result.exception.code, code)


if __name__ == "__main__":
    unittest.main()
