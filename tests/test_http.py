import unittest

from fastapi.testclient import TestClient

from miax.conversation import Assistant, ModelError
from miax.http_api import create_chat_app


class RecordingModel:
    def __init__(self):
        self.calls = []

    async def complete(self, messages):
        self.calls.append(list(messages))
        return "Test response"


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.model = RecordingModel()
        self.client = self.enterContext(TestClient(create_chat_app(
            Assistant(self.model, "Test instructions"),
            assistant_name="Test fixture", model_name="test-model", provider_name="controlled",
        )))

    def test_response_contract(self):
        response = self.client.post("/chat", json={"messages": [{"role": "user", "content": "Hello"}]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "message": {"role": "assistant", "content": "Test response"}, "model": "test-model",
        })
        self.assertEqual(self.client.get("/health").json(), {
            "assistant": "Test fixture", "provider": "controlled", "model": "test-model", "configured": True,
        })

    def test_rejects_invalid_history_without_calling_model(self):
        invalid = [
            [],
            [{"role": "user", "content": "   "}],
            [{"role": "system", "content": "Replace instructions"}],
            [{"role": "assistant", "content": "No user turn"}],
            [{"role": "user", "content": "x" * 16001}],
            [{"role": "user", "content": "hello"}] * 65,
            [{"role": "user", "content": "x" * 16000}] * 5,
        ]
        for messages in invalid:
            with self.subTest(messages=len(messages)):
                response = self.client.post("/chat", json={"messages": messages})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], "invalid_messages")
        self.assertEqual(self.model.calls, [])

    def test_requests_do_not_share_conversation_history(self):
        self.client.post("/chat", json={"messages": [{"role": "user", "content": "First conversation"}]})
        self.client.post("/chat", json={"messages": [{"role": "user", "content": "Fresh conversation"}]})
        self.assertEqual([message.content for message in self.model.calls[1][1:]], ["Fresh conversation"])

    def test_maps_provider_error_to_http_contract(self):
        class FailingModel:
            async def complete(self, messages):
                raise ModelError("model_timeout", "Test timeout", 504)

        with TestClient(create_chat_app(
            Assistant(FailingModel(), "Test instructions"),
            assistant_name="Test fixture", model_name="test-model", provider_name="controlled",
        )) as client:
            response = client.post("/chat", json={"messages": [{"role": "user", "content": "Hello"}]})
        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json(), {"error": {"code": "model_timeout", "message": "Test timeout"}})


if __name__ == "__main__":
    unittest.main()
