import unittest

from miax.conversation import Assistant, Message, ModelError


class ConversationTests(unittest.IsolatedAsyncioTestCase):
    async def test_preserves_instructions_history_and_per_request_model(self):
        calls = []

        class Provider:
            async def complete(self, messages, *, model):
                calls.append((list(messages), model))
                return f"Reply from {model}"

        history = [Message("user", "Hello"), Message("assistant", "Hi"), Message("user", "Continue")]
        assistant = Assistant(Provider(), "Supplied instructions")
        self.assertEqual(await assistant.reply(history, model="small"), Message("assistant", "Reply from small"))
        self.assertEqual(await assistant.reply(history, model="large"), Message("assistant", "Reply from large"))
        self.assertEqual(calls, [([Message("system", "Supplied instructions"), *history], name) for name in ["small", "large"]])
        self.assertEqual(len(history), 3)

    async def test_empty_reply_is_an_error(self):
        class EmptyProvider:
            async def complete(self, messages, *, model):
                return " "

        with self.assertRaises(ModelError) as result:
            await Assistant(EmptyProvider(), "Instructions").reply([Message("user", "Hello")], model="test")
        self.assertEqual(result.exception.code, "empty_response")


if __name__ == "__main__":
    unittest.main()
