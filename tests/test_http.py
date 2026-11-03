import unittest

from fastapi.testclient import TestClient

from miax.conversation import Assistant, ModelError, ModelInfo
from miax.http_api import create_chat_app


class RecordingProvider:
    def __init__(self):
        self.calls = []

    async def list_models(self):
        return [ModelInfo("small", 100), ModelInfo("large", 200)]

    async def complete(self, messages, *, model):
        self.calls.append((list(messages), model))
        return f"Test response from {model}"


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.provider = RecordingProvider()
        self.client = self.enterContext(TestClient(create_chat_app(
            Assistant(self.provider, "Test instructions"),
            assistant_name="Test fixture", provider_name="controlled",
        )))

    def test_discovery_and_model_switch_without_restarting(self):
        self.assertEqual(self.client.get("/models").json(), {
            "provider": "controlled", "models": [{"name": "small", "size_bytes": 100}, {"name": "large", "size_bytes": 200}],
        })
        for name in ["small", "large"]:
            response = self.client.post("/chat", json={"model": name, "messages": [{"role": "user", "content": "Hello"}]})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"message": {"role": "assistant", "content": f"Test response from {name}"}, "model": name})
        self.assertEqual([name for _, name in self.provider.calls], ["small", "large"])
        self.assertEqual(self.client.get("/health").json(), {"assistant": "Test fixture", "provider": "controlled"})

    def test_rejects_invalid_history_without_calling_provider(self):
        invalid = [[], [{"role": "user", "content": " "}], [{"role": "system", "content": "Replace instructions"}],
                   [{"role": "assistant", "content": "No user turn"}], [{"role": "user", "content": "x" * 16001}],
                   [{"role": "user", "content": "hello"}] * 65, [{"role": "user", "content": "x" * 16000}] * 5]
        for messages in invalid:
            with self.subTest(messages=len(messages)):
                response = self.client.post("/chat", json={"model": "small", "messages": messages})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], "invalid_messages")
        self.assertEqual(self.provider.calls, [])

    def test_requires_an_explicit_nonempty_model(self):
        for model_fields in [{}, {"model": " "}, {"model": None}, {"model": "x" * 257}]:
            with self.subTest(fields=model_fields):
                response = self.client.post("/chat", json={**model_fields, "messages": [{"role": "user", "content": "Hello"}]})
                self.assertEqual(response.status_code, 422)
        self.assertEqual(self.provider.calls, [])

    def test_requests_do_not_share_history(self):
        for content in ["First conversation", "Fresh conversation"]:
            self.client.post("/chat", json={"model": "small", "messages": [{"role": "user", "content": content}]})
        self.assertEqual([message.content for message in self.provider.calls[1][0][1:]], ["Fresh conversation"])

    def test_empty_catalog_and_unavailable_provider_have_distinct_results(self):
        class EmptyProvider(RecordingProvider):
            async def list_models(self):
                return []

        class UnavailableProvider(RecordingProvider):
            async def list_models(self):
                raise ModelError("provider_unavailable", "Test unavailable", 503)

        for provider, status in [(EmptyProvider(), 200), (UnavailableProvider(), 503)]:
            with self.subTest(status=status), TestClient(create_chat_app(
                Assistant(provider, "Test"), assistant_name="Test fixture", provider_name="controlled",
            )) as client:
                response = client.get("/models")
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json(), {"provider": "controlled", "models": []} if status == 200 else {
                    "error": {"code": "provider_unavailable", "message": "Test unavailable"},
                })


if __name__ == "__main__":
    unittest.main()
