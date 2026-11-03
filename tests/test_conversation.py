import unittest

from miax.conversation import Assistant, Message, ModelError


class ConversationTests(unittest.IsolatedAsyncioTestCase):
    async def test_supplies_instructions_and_preserves_history(self):
        calls = []

        class RecordingModel:
            async def complete(self, messages):
                calls.append(list(messages))
                return "Reply"

        history = [Message("user", "Hello"), Message("assistant", "Hi"), Message("user", "Continue")]
        assistant = Assistant(RecordingModel(), "Supplied instructions")
        self.assertEqual(await assistant.reply(history), Message("assistant", "Reply"))
        self.assertEqual(calls, [[Message("system", "Supplied instructions"), *history]])
        self.assertEqual(len(history), 3)

    async def test_empty_reply_is_an_error(self):
        class EmptyModel:
            async def complete(self, messages):
                return " "

        with self.assertRaises(ModelError) as result:
            await Assistant(EmptyModel(), "Instructions").reply([Message("user", "Hello")])
        self.assertEqual(result.exception.code, "empty_response")


if __name__ == "__main__":
    unittest.main()
