import asyncio
from contextlib import aclosing
import json
import unittest

import httpx

from miax.providers.openai_compatible import OpenAICompatibleProvider
from miax.conversation import ConversationRunner
from miax.messages import Message
from miax.neural import NeuralEngine
from miax.providers.base import ModelConnection
from miax.providers.errors import ProviderError
from miax.providers.ollama import OllamaProvider


class WireStream(httpx.AsyncByteStream):
    def __init__(self, chunks, gate=None):
        self.chunks, self.gate = chunks, gate
        self.closed = False

    async def __aiter__(self):
        for index, chunk in enumerate(self.chunks):
            if index and self.gate:
                await self.gate.wait()
            yield chunk

    async def aclose(self):
        self.closed = True


def ollama(content, done=False, **extra):
    return (json.dumps({"message": {"role": "assistant", "content": content}, "done": done, **extra}) + "\n").encode()


def sse(content=None, reason=None):
    return ("data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": reason}]}) + "\n\n").encode()


class StreamingTests(unittest.IsolatedAsyncioTestCase):
    def conversation(self, connections, instructions):
        neural = NeuralEngine(connections)
        self.addAsyncCleanup(neural.aclose)
        return ConversationRunner(neural, instructions)

    def provider(self, kind, wire, requests, status=200):
        def handle(request):
            requests.append(request)
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "test", "size": 1}]})
            if request.url.path == "/api/show":
                return httpx.Response(200, json={"capabilities": ["completion"]})
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "test"}]})
            return httpx.Response(status, stream=wire)
        client = httpx.AsyncClient(base_url="http://fixture", transport=httpx.MockTransport(handle))
        provider = OllamaProvider(client) if kind == "ollama" else OpenAICompatibleProvider(client, "http://fixture/v1", ("test",), "synthetic-secret")
        return client, provider

    async def test_each_adapter_delivers_incrementally_and_cancellation_closes_upstream(self):
        for kind in ["ollama", "api"]:
            with self.subTest(kind=kind):
                gate, requests = asyncio.Event(), []
                wire = WireStream([ollama("First") if kind == "ollama" else sse("First"), b"unused"], gate)
                client, provider = self.provider(kind, wire, requests)
                async with client:
                    assistant = self.conversation({"local": ModelConnection("local", "Fixture", kind, provider)}, "Instructions")
                    async with aclosing(assistant.stream_reply([Message("user", "Hello")], connection_id="local", model="test")) as stream:
                        self.assertEqual(await anext(stream), "First")
                        self.assertFalse(wire.closed)
                        body = json.loads(requests[-1].content)
                        self.assertTrue(body["stream"])
                        self.assertEqual(body["messages"], [{"role": "system", "content": "Instructions"}, {"role": "user", "content": "Hello"}])
                        waiting = asyncio.create_task(anext(stream))
                        await asyncio.sleep(0)
                        waiting.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await waiting
                    self.assertTrue(wire.closed)
                    self.assertEqual(sum(r.url.path.endswith(("/chat", "/completions")) for r in requests), 1)

    async def test_clean_finish_utf8_and_sse_comments(self):
        for kind, chunks in [
            ("ollama", [ollama("Hé"), ollama("llo", True, done_reason="stop")]),
            ("api", [b": keepalive\n\ndata: {\"choices\":[]}\n\n", sse("Hé"), sse("llo"), sse(reason="stop"), b"data: [DONE]\n\n"]),
        ]:
            wire = WireStream([bytes([byte]) for chunk in chunks for byte in chunk])
            client, provider = self.provider(kind, wire, [])
            async with client:
                result = [part async for part in provider.stream([], model="test")]
            self.assertEqual("".join(result), "Héllo")
            self.assertTrue(wire.closed)

    async def test_eof_length_and_malformed_events_never_look_complete(self):
        cases = [("ollama", [ollama("Partial")]), ("api", [sse("Partial")]),
                 ("ollama", [ollama("Partial", True, done_reason="length")]),
                 ("api", [sse("Partial"), sse(reason="length")]),
                 ("api", [sse("Partial"), b"data: [DONE]\n\n"]),
                 ("ollama", [b'not-json\n']), ("api", [b'data: {"error":"synthetic-secret"}\n\n'])]
        for kind, chunks in cases:
            with self.subTest(kind=kind, chunks=chunks):
                wire = WireStream(chunks)
                client, provider = self.provider(kind, wire, [])
                async with client, aclosing(provider.stream([], model="test")) as stream:
                    with self.assertRaises(ProviderError) as error:
                        async for _ in stream:
                            pass
                self.assertNotIn("synthetic-secret", str(error.exception))
                self.assertTrue(wire.closed)

    async def test_stream_errors_are_safe_and_no_retry_occurs(self):
        for kind in ["ollama", "api"]:
            for status in [401, 404, 429, 500]:
                wire, requests = WireStream([b"synthetic-secret"]), []
                client, provider = self.provider(kind, wire, requests, status)
                async with client:
                    with self.assertRaises(ProviderError) as error:
                        async for _ in provider.stream([], model="test"):
                            pass
                self.assertNotIn("synthetic-secret", str(error.exception))
                self.assertEqual(len(requests), 3 if kind == "ollama" else 1)
                self.assertTrue(wire.closed)

    async def test_stream_preserves_model_guards_and_missing_connection(self):
        for kind in ["ollama", "api"]:
            requests = []
            client, provider = self.provider(kind, WireStream([]), requests)
            async with client:
                with self.assertRaises(ProviderError):
                    async for _ in provider.stream([], model="remote:cloud"):
                        pass
                self.assertEqual(requests, [])
        with self.assertRaises(ProviderError):
            async for _ in self.conversation({}, "Instructions").stream_reply([], connection_id="missing", model="test"):
                pass

    async def test_closing_assistant_iterator_closes_provider(self):
        closed = asyncio.Event()
        class Provider:
            async def stream(self, messages, *, model):
                try:
                    yield "First"
                    await asyncio.Event().wait()
                finally:
                    closed.set()
        assistant = self.conversation({"local": ModelConnection("local", "Local", "test", Provider())}, "Instructions")
        stream = assistant.stream_reply([], connection_id="local", model="test")
        self.assertEqual(await anext(stream), "First")
        await stream.aclose()
        self.assertTrue(closed.is_set())

    async def test_selection_is_captured_before_task_scheduling_and_empty_text_fails(self):
        class Provider:
            async def stream(self, messages, *, model):
                yield model
        assistant = self.conversation({"local": ModelConnection("local", "Local", "test", Provider())}, "Instructions")
        stream = assistant.stream_reply([], connection_id="local", model="original")
        assistant.neural.replace({})
        self.assertEqual([part async for part in stream], ["original"])
        assistant.neural.replace({"local": ModelConnection("local", "Local", "test", Provider())})
        with self.assertRaises(ProviderError) as error:
            async for _ in assistant.stream_reply([], connection_id="local", model=" "):
                pass
        self.assertEqual(error.exception.code, "empty_response")
