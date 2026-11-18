import asyncio
import unittest

from miax.conversation import ConversationRunner
from miax.messages import Message
from miax.neural import InferenceCancelled, NeuralEngine
from miax.providers.base import ModelConnection
from miax.providers.errors import ProviderError


class ConversationTests(unittest.IsolatedAsyncioTestCase):
    def conversation(self, connections, instructions):
        neural = NeuralEngine(connections)
        self.addAsyncCleanup(neural.aclose)
        return ConversationRunner(neural, instructions)

    async def test_preserves_instructions_history_and_per_request_model(self):
        calls = []

        class Provider:
            async def complete(self, messages, *, model):
                calls.append((list(messages), model))
                return f"Reply from {model}"

        history = [Message("user", "Hello"), Message("assistant", "Hi"), Message("user", "Continue")]
        assistant = self.conversation({"local": ModelConnection("local", "Local", "controlled", Provider())}, "Supplied instructions")
        self.assertEqual(await assistant.reply(history, connection_id="local", model="small"), Message("assistant", "Reply from small"))
        self.assertEqual(await assistant.reply(history, connection_id="local", model="large"), Message("assistant", "Reply from large"))
        self.assertEqual(calls, [([Message("system", "Supplied instructions"), *history], name) for name in ["small", "large"]])
        self.assertEqual(len(history), 3)

    async def test_empty_reply_is_an_error(self):
        class EmptyProvider:
            async def complete(self, messages, *, model):
                return " "

        with self.assertRaises(ProviderError) as result:
            await self.conversation({"local": ModelConnection("local", "Local", "controlled", EmptyProvider())}, "Instructions").reply([Message("user", "Hello")], connection_id="local", model="test")
        self.assertEqual(result.exception.code, "empty_response")

    async def test_inflight_reply_keeps_its_connection_after_settings_change(self):
        started, finish = asyncio.Event(), asyncio.Event()

        class WaitingProvider:
            async def complete(self, messages, *, model):
                started.set()
                await finish.wait()
                return "Original connection reply"

        assistant = self.conversation({"local": ModelConnection("local", "Local", "controlled", WaitingProvider())}, "Instructions")
        reply = asyncio.create_task(assistant.reply([Message("user", "Hello")], connection_id="local", model="test"))
        await asyncio.wait_for(started.wait(), timeout=1)
        assistant.neural.replace({})
        finish.set()
        self.assertEqual(await reply, Message("assistant", "Original connection reply"))
        with self.assertRaises(ProviderError):
            await assistant.reply([Message("user", "Next turn")], connection_id="local", model="test")

    async def test_engine_shutdown_cancels_conversation_inference(self):
        started, closed = asyncio.Event(), asyncio.Event()

        class WaitingProvider:
            async def complete(self, messages, *, model):
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()

        assistant = self.conversation({"local": ModelConnection("local", "Local", "controlled", WaitingProvider())}, "")
        reply = asyncio.create_task(assistant.reply([Message("user", "Hello")], connection_id="local", model="test"))
        await asyncio.wait_for(started.wait(), timeout=1)
        await assistant.neural.aclose()
        with self.assertRaises(InferenceCancelled):
            await reply
        self.assertTrue(closed.is_set())


if __name__ == "__main__":
    unittest.main()
