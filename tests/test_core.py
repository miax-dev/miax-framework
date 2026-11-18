"""MIAX Core lifecycle, Tool Engine and the reusable tool agent."""

import asyncio
import json
import unittest

import httpx

from miax.agents import Completed, TextDelta, ToolAgent, ToolFinished
from miax.core import Core, CoreError, FunctionModule
from miax.messages import Message, ToolCall
from miax.neural import NeuralEngine
from miax.providers.base import ModelConnection
from miax.providers.ollama import OllamaProvider
from miax.providers.openai_compatible import OpenAICompatibleProvider
from miax.tools import NativeTools, ToolEngine, ToolEngineModule, ToolProviderModule


class CoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_dependency_order_replay_and_reverse_stop(self):
        events = []
        core = Core()
        core.add(FunctionModule('consumer', requires=('test.thing/1',),
                                start=lambda context: events.append(('start', 'consumer', context.require('test.thing/1'))),
                                stop=lambda: events.append(('stop', 'consumer'))))
        core.add(FunctionModule('provider', provides=('test.thing/1',), start=lambda _context: {'test.thing/1': 'impl'},
                                stop=lambda: events.append(('stop', 'provider'))))
        await core.start()
        self.assertEqual(core.status()['modules']['consumer']['state'], 'active')
        await core.stop()
        self.assertEqual(events, [('start', 'consumer', 'impl'), ('stop', 'consumer'), ('stop', 'provider')])
        self.assertEqual(core.registry.providers('test.thing/1'), ())

    async def test_missing_dependency_and_failed_start_roll_back(self):
        core = Core()
        core.add(FunctionModule('lonely', requires=('test.absent/1',)))
        with self.assertRaises(CoreError):
            await core.start()
        stopped = []
        core = Core()
        core.add(FunctionModule('first', stop=lambda: stopped.append('first')))
        core.add(FunctionModule('broken', start=lambda _context: 1 / 0))
        with self.assertRaises(ZeroDivisionError):
            await core.start()
        self.assertEqual((stopped, core.state, core.status()['modules']['broken']['state']), (['first'], 'stopped', 'failed'))

    async def test_tool_engine_discovers_providers_registered_in_any_order(self):
        tools = NativeTools('test.tools')
        tools.tool('echo', 'Echo', {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']})(lambda text: text)
        engine = ToolEngine()
        core = Core()
        core.add(ToolProviderModule(tools))
        core.add(ToolEngineModule(engine))
        await core.start()
        self.assertEqual([spec.name for spec in engine.specs()], ['echo'])
        self.assertEqual((await engine.invoke(ToolCall('1', 'echo', {'text': 'hi'}))).content, 'hi')
        self.assertTrue((await engine.invoke(ToolCall('2', 'echo', {}))).is_error)
        self.assertTrue((await engine.invoke(ToolCall('3', 'missing', {}))).is_error)
        await core.stop()
        self.assertEqual(engine.specs(), ())


class ScriptedProvider:
    def __init__(self, turns):
        self.turns, self.seen = list(turns), []

    async def stream_turn(self, messages, *, model, tools=()):
        self.seen.append((list(messages), [tool.name for tool in tools]))
        for item in self.turns.pop(0):
            yield item

    async def complete_turn(self, messages, *, model, tools=()):
        raise AssertionError('not used')

    async def complete(self, messages, *, model):
        raise AssertionError('not used')

    def stream(self, messages, *, model):
        raise AssertionError('not used')


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_includes_snapshot_text_when_execution_starts_eagerly(self):
        class Provider:
            async def stream(self, messages, *, model):
                yield 'Already generated'
                yield ' and live.'

        neural = NeuralEngine()
        self.addAsyncCleanup(neural.aclose)
        loop = asyncio.get_running_loop()
        previous = loop.get_task_factory()
        loop.set_task_factory(asyncio.eager_task_factory)
        try:
            events = [event async for event in ToolAgent().run(
                neural, [Message('user', 'Hello')], connection=ModelConnection('x', 'X', 'test', Provider()), model='m')]
        finally:
            loop.set_task_factory(previous)
        self.assertEqual(''.join(event.text for event in events if isinstance(event, TextDelta)),
                         'Already generated and live.')
        self.assertEqual(events[-1], Completed('Already generated and live.', 1))

    async def test_agent_runs_tools_and_feeds_results_back(self):
        tools = NativeTools('test.tools')
        tools.tool('get_time', 'Time')(lambda: '15:00')
        engine = ToolEngine()
        engine.add_provider(tools)
        provider = ScriptedProvider([['Checking.', ToolCall('c1', 'get_time', {})], ['It is 15:00.']])
        neural = NeuralEngine()
        self.addAsyncCleanup(neural.aclose)
        events = [event async for event in ToolAgent(engine).run(
            neural, [Message('user', 'Time?')], connection=ModelConnection('x', 'X', 'test', provider), model='m')]
        text = ''.join(event.text for event in events if isinstance(event, TextDelta))
        self.assertEqual(text, 'Checking.\n\nIt is 15:00.')
        self.assertEqual(next(event for event in events if isinstance(event, ToolFinished)).result.content, '15:00')
        self.assertEqual(events[-1], Completed('It is 15:00.', 2))
        second = provider.seen[1][0]
        self.assertEqual((second[-2].tool_calls[0].name, second[-1].role, second[-1].content), ('get_time', 'tool', '15:00'))


class ProviderToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_ollama_offers_tools_only_to_tool_capable_models(self):
        bodies = []

        def handler(request):
            if request.url.path == '/api/tags':
                return httpx.Response(200, json={'models': [{'name': 'm', 'size': 1}]})
            if request.url.path == '/api/show':
                return httpx.Response(200, json={'capabilities': ['completion', 'tools']})
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={'message': {'role': 'assistant', 'content': '', 'tool_calls': [
                {'function': {'name': 'get_time', 'arguments': {}}}]}})

        tools = NativeTools('t')
        tools.tool('get_time', 'Time')(lambda: '')
        async with httpx.AsyncClient(base_url='http://localhost', transport=httpx.MockTransport(handler)) as client:
            reply = await OllamaProvider(client).complete_turn([Message('user', 'hi')], model='m', tools=tools.tools())
        self.assertEqual(bodies[0]['tools'][0]['function']['name'], 'get_time')
        self.assertEqual(reply.tool_calls[0].name, 'get_time')

    async def test_openai_streamed_tool_call_fragments_are_assembled(self):
        events = [
            {'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': 'c1', 'function': {'name': 'get_', 'arguments': '{"time'}}]}}]},
            {'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'function': {'name': 'time', 'arguments': 'zone": "UTC"}'}}]}}]},
            {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]},
        ]
        content = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'
        transport = httpx.MockTransport(lambda request: httpx.Response(200, text=content))
        tools = NativeTools('t')
        tools.tool('get_time', 'Time')(lambda timezone: '')
        async with httpx.AsyncClient(transport=transport) as client:
            provider = OpenAICompatibleProvider(client, 'http://api', ('m',))
            items = [item async for item in provider.stream_turn([Message('user', 'hi')], model='m', tools=tools.tools())]
        self.assertEqual(items, [ToolCall('c1', 'get_time', {'timezone': 'UTC'})])
