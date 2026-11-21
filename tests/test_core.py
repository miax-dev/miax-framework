"""MIAX Core lifecycle, and Tool Engine."""

import json
import unittest

import httpx

from miax.core import MODULE_TYPE, Core, CoreError, FunctionModule, ModuleManager
from miax.identity import IdentityRegistry
from miax.neural.text.messages import Message, ToolCall, ToolSpec
from miax.neural.providers.capabilities import ProviderReceipt
from miax.neural.providers.ollama import OllamaProvider
from miax.neural.providers.openai_compatible import OpenAICompatibleProvider
from miax.tools import NativeTools, ToolDefinition, ToolEngine, ToolEngineModule, ToolProviderModule


class CoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_dependency_order_replay_and_reverse_stop(self):
        events = []
        core = Core()
        core.modules.add(FunctionModule('consumer', requires=('test.thing/1',),
                                start=lambda context: events.append(('start', 'consumer', context.require('test.thing/1'))),
                                stop=lambda: events.append(('stop', 'consumer'))))
        core.modules.add(FunctionModule('provider', provides=('test.thing/1',), start=lambda _context: {'test.thing/1': 'impl'},
                                stop=lambda: events.append(('stop', 'provider'))))
        await core.modules.start()
        self.assertEqual(core.modules.status()['modules']['consumer']['state'], 'active')
        await core.modules.stop()
        self.assertEqual(events, [('start', 'consumer', 'impl'), ('stop', 'consumer'), ('stop', 'provider')])
        self.assertEqual(core.registry.providers('test.thing/1'), ())

    async def test_missing_dependency_and_failed_start_roll_back(self):
        core = Core()
        core.modules.add(FunctionModule('lonely', requires=('test.absent/1',)))
        with self.assertRaises(CoreError):
            await core.modules.start()
        stopped = []
        core = Core()
        core.modules.add(FunctionModule('first', stop=lambda: stopped.append('first')))
        core.modules.add(FunctionModule('broken', start=lambda _context: 1 / 0))
        with self.assertRaises(ZeroDivisionError):
            await core.modules.start()
        self.assertEqual((stopped, core.modules.state, core.modules.status()['modules']['broken']['state']), (['first'], 'stopped', 'failed'))

    async def test_tool_engine_discovers_providers_registered_in_any_order(self):
        tools = NativeTools('test.tools')
        definition = ToolDefinition('echo', 'Echo', {
            'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text'],
        })
        tools.add(definition, lambda text: text)
        engine = ToolEngine()
        core = Core()
        core.modules.add(ToolProviderModule(tools))
        core.modules.add(ToolEngineModule(engine))
        await core.modules.start()
        self.assertEqual(engine.specs(), (definition,))
        self.assertEqual((await engine.invoke('echo', {'text': 'hi'})).content, 'hi')
        self.assertTrue((await engine.invoke('echo', {})).is_error)
        self.assertTrue((await engine.invoke('missing', {})).is_error)
        await core.modules.stop()
        self.assertEqual(engine.specs(), ())

    async def test_module_identity_must_be_a_live_authority_in_this_registry(self):
        identities = IdentityRegistry()
        identities.register_type(MODULE_TYPE, authority=identities.root, can_issue=True, durable=False)
        authority = identities.issue(MODULE_TYPE, issuer=identities.root)
        core = Core(identities)
        core.modules.add(FunctionModule('plain'))
        core.modules.add(FunctionModule('miax.neural', identity=authority))
        self.assertEqual(core.modules.module('miax.neural').id, 'miax.neural')
        self.assertIs(core.modules.module('miax.neural').identity, authority)
        plain = core.modules.module('plain').identity
        self.assertEqual(core.identities.resolve(plain).type_id, MODULE_TYPE)
        self.assertEqual(core.identities.resolve(plain).issuer, identities.root)
        await core.modules.start()
        await core.modules.stop()

        with self.assertRaises(CoreError) as foreign_core:
            Core().modules.add(FunctionModule('orphan', identity=authority))
        self.assertEqual(foreign_core.exception.code, 'unknown_identity')
        with self.assertRaises(CoreError) as named:
            core.modules.add(FunctionModule('named', identity='miax.neural'))
        self.assertEqual(named.exception.code, 'invalid_module')

        other = IdentityRegistry()
        other.register_type(MODULE_TYPE, authority=other.root, can_issue=True, durable=False)
        foreign = other.issue(MODULE_TYPE, issuer=other.root)
        with self.assertRaises(CoreError) as unknown:
            core.modules.add(FunctionModule('foreign', identity=foreign))
        self.assertEqual(unknown.exception.code, 'unknown_identity')

        subjects = IdentityRegistry()
        subjects.register_type(MODULE_TYPE, authority=subjects.root, can_issue=False, durable=False)
        with self.assertRaises(CoreError) as not_authority:
            Core(subjects)
        self.assertEqual(not_authority.exception.code, 'not_an_authority')

        identities.register_type('miax.neural.request/1', authority=authority, can_issue=False, durable=False)
        request = identities.issue('miax.neural.request/1', issuer=authority)
        with self.assertRaises(CoreError) as wrong_type:
            core.modules.add(FunctionModule('request', identity=request))
        self.assertEqual(wrong_type.exception.code, 'invalid_module')

        identities.retire(authority, issuer=identities.root)
        with self.assertRaises(CoreError) as retired:
            core.modules.add(FunctionModule('retired', identity=authority))
        self.assertEqual(retired.exception.code, 'retired')

    def test_module_manager_holds_the_entries(self):
        core = Core()
        module = FunctionModule('kept')
        self.assertIsInstance(core.modules, ModuleManager)
        self.assertIs(core.modules._registry, core.registry)
        self.assertIs(core.modules._identities, core.identities)
        self.assertFalse(any(hasattr(core, name) for name in ('add', 'module', 'start', 'stop', 'status', 'state', '_entries')))
        core.modules.add(module)
        self.assertIs(core.modules._entries['kept'].module, module)
        self.assertIs(core.modules.module('kept'), module)
        self.assertEqual(core.modules.state, 'stopped')


class ProviderToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_ollama_offers_tools_only_to_tool_capable_models(self):
        bodies = []

        def handler(request):
            if request.url.path == '/api/tags':
                return httpx.Response(200, json={'models': [{'name': 'm', 'size': 1}]})
            if request.url.path == '/api/show':
                return httpx.Response(200, json={'capabilities': ['completion', 'tools']})
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={'done': True, 'message': {'role': 'assistant', 'content': '', 'tool_calls': [
                {'function': {'name': 'get_time', 'arguments': {}}}]}})

        tools = (ToolSpec('get_time', 'Time'),)
        async with httpx.AsyncClient(base_url='http://localhost', transport=httpx.MockTransport(handler)) as client:
            calls = [event async for event in OllamaProvider(client).generate(
                [Message('user', 'hi')], model='m', tools=tools, settings={}, stream=False)
                if isinstance(event, ToolCall)]
        self.assertEqual(bodies[0]['tools'][0]['function']['name'], 'get_time')
        self.assertEqual(calls[0].name, 'get_time')

    async def test_openai_streamed_tool_call_fragments_are_assembled(self):
        events = [
            {'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': 'c1', 'function': {'name': 'get_', 'arguments': '{"time'}}]}}]},
            {'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'function': {'name': 'time', 'arguments': 'zone": "UTC"}'}}]}}]},
            {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]},
        ]
        content = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'
        transport = httpx.MockTransport(lambda request: httpx.Response(200, text=content))
        tools = (ToolSpec('get_time', 'Time'),)
        async with httpx.AsyncClient(transport=transport) as client:
            provider = OpenAICompatibleProvider(client, 'http://api', ('m',))
            items = [item async for item in provider.generate([Message('user', 'hi')], model='m', tools=tools, settings={})
                     if not isinstance(item, ProviderReceipt)]
        self.assertEqual(items, [ToolCall('c1', 'get_time', {'timezone': 'UTC'})])
