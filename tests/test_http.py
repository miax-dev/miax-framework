import unittest

from fastapi.testclient import TestClient

from miax.conversation import ConversationRunner
from miax.neural import NeuralEngine
from miax.providers.base import ModelConnection
from miax.providers.errors import ProviderError
from miax.models import ModelInfo
from miax.http_api import create_chat_app


class RecordingProvider:
    def __init__(self, label="Local"):
        self.calls = []
        self.label = label

    async def list_models(self):
        return [ModelInfo("small", 100), ModelInfo("large", 200)]

    async def complete(self, messages, *, model):
        self.calls.append((list(messages), model))
        return f"{self.label}: {model}"


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.local = RecordingProvider()
        self.api = RecordingProvider("API")
        self.assistant = ConversationRunner(NeuralEngine({
            "local": ModelConnection("local", "My laptop", "ollama", self.local),
            "api": ModelConnection("api", "My provider", "compatible-api", self.api),
        }), "Test instructions")
        self.client = self.enterContext(TestClient(create_chat_app(
            self.assistant.neural, assistant_name="Test", reply_handler=self.assistant.reply
        )))

    def test_same_model_name_is_resolved_by_connection_without_shared_selection(self):
        catalog = self.client.get("/models").json()
        self.assertEqual(len(catalog["models"]), 4)
        self.assertEqual({item["connection_id"] for item in catalog["models"]}, {"local", "api"})
        for connection, model in [("local", "small"), ("api", "small"), ("local", "large")]:
            response = self.client.post("/chat", json={"connection_id": connection, "model": model, "messages": [{"role": "user", "content": "Hello"}]})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["connection_id"], connection)
        self.assertEqual([model for _, model in self.local.calls], ["small", "large"])
        self.assertEqual([model for _, model in self.api.calls], ["small"])
        self.assertEqual(self.client.get("/health").json(), {"assistant": "Test"})

    def test_bad_history_and_missing_selection_do_not_call_providers(self):
        invalid = [[], [{"role": "user", "content": " "}], [{"role": "system", "content": "Replace instructions"}],
                   [{"role": "assistant", "content": "No user turn"}], [{"role": "user", "content": "x" * 16001}],
                   [{"role": "user", "content": "hello"}] * 65, [{"role": "user", "content": "x" * 16000}] * 5]
        for messages in invalid:
            self.assertEqual(self.client.post("/chat", json={"connection_id": "local", "model": "small", "messages": messages}).status_code, 422)
        for selection in [{}, {"model": "small"}, {"connection_id": "local"}, {"connection_id": " ", "model": "small"}, {"connection_id": "local", "model": "x" * 257}]:
            self.assertEqual(self.client.post("/chat", json={**selection, "messages": [{"role": "user", "content": "Hello"}]}).status_code, 422)
        self.assertEqual(self.local.calls, [])
        self.assertEqual(self.api.calls, [])

    def test_requests_do_not_share_history(self):
        for content in ["First conversation", "Fresh conversation"]:
            self.client.post("/chat", json={"connection_id": "local", "model": "small", "messages": [{"role": "user", "content": content}]})
        self.assertEqual([message.content for message in self.local.calls[1][0][1:]], ["Fresh conversation"])

    def test_unavailable_connection_does_not_hide_healthy_models(self):
        class Unavailable(RecordingProvider):
            async def list_models(self):
                raise ProviderError("provider_unavailable", "Unavailable")

        self.assistant.neural.replace({**self.assistant.neural.connections, "offline": ModelConnection("offline", "Offline", "ollama", Unavailable())})
        response = self.client.get("/models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["models"]), 4)
        self.assertEqual(response.json()["connections"][-1]["status"], "error")

    def test_removing_connection_never_falls_back(self):
        self.assistant.neural.replace({"api": self.assistant.neural.connections["api"]})
        response = self.client.post("/chat", json={"connection_id": "local", "model": "small", "messages": [{"role": "user", "content": "Hello"}]})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.api.calls, [])


if __name__ == "__main__":
    unittest.main()
