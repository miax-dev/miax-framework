"""MIAX Core lifecycle, and Tool Engine."""

import asyncio
import json
import unittest

import httpx

from miax.core import MODULE_TYPE, Core, CoreError, FunctionModule, ModuleManager
from miax.identity import IdentityRegistry
from miax.neural.text.messages import Message, ToolCall, ToolSpec
from miax.neural.providers.capabilities import ProviderReceipt
from miax.neural.providers.ollama import OllamaProvider
from miax.neural.providers.openai_compatible import OpenAICompatibleProvider
from miax.tools import (
    CALL_TYPE, TOOL_TYPE, NativeTools, ToolDefinition, ToolEngine, ToolEngineModule, ToolError, ToolHints,
    ToolProviderModule,
)
from miax.tools.system import system_tools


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
        definition = ToolDefinition('echo', 'Echo', {
            'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text'],
        })
        for engine_first in (False, True):
            with self.subTest(engine_first=engine_first):
                tools = NativeTools('test.tools')
                tools.add(definition, lambda text: text)
                engine = ToolEngine()
                core = Core()
                modules = [ToolEngineModule(engine), ToolProviderModule(tools)] if engine_first else [
                    ToolProviderModule(tools), ToolEngineModule(engine)]
                for module in modules:
                    core.modules.add(module)
                await core.modules.start()
                self.assertIs(engine.identities, core.identities)
                self.assertIs(tools.authority, core.modules.module('test.tools').identity)
                registered = engine.specs()
                self.assertEqual(len(registered), 1)
                self.assertEqual(registered[0].definition, definition)
                self.assertEqual(registered[0].provider_id, 'test.tools')
                self.assertEqual(registered[0].spec(), ToolSpec('echo', 'Echo', definition.parameters))
                record = core.identities.resolve(registered[0].identity)
                self.assertEqual((record.type_id, record.issuer, record.state), (TOOL_TYPE, tools.authority, 'active'))
                tool_type = core.identities.definition(TOOL_TYPE)
                self.assertEqual((tool_type.can_issue, tool_type.durable, tool_type.registrar),
                                 (False, False, core.identities.root))
                result = await engine.invoke('echo', {'text': 'hi'})
                self.assertEqual((result.content, result.code, result.is_error), ('hi', 'ok', False))
                self.assertEqual(core.identities.resolve(result.identity).state, 'retired')
                self.assertEqual(core.identities.resolve(result.identity).type_id, CALL_TYPE)
                missing = await engine.invoke('echo', {})
                self.assertEqual(missing.code, 'invalid_arguments')
                self.assertTrue(missing.is_error)
                self.assertEqual(core.identities.resolve(missing.identity).state, 'retired')
                before = len(core.identities.issued_by(tools.authority, type_id=CALL_TYPE))
                unknown = await engine.invoke('missing', {})
                self.assertEqual((unknown.code, unknown.identity, unknown.is_error), ('unknown_tool', None, True))
                self.assertEqual(len(core.identities.issued_by(tools.authority, type_id=CALL_TYPE)), before)
                identity = registered[0].identity
                await core.modules.stop()
                self.assertEqual(engine.specs(), ())
                self.assertEqual(core.identities.resolve(identity).state, 'retired')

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


class ToolEngineTests(unittest.IsolatedAsyncioTestCase):
    def engine(self):
        identities = IdentityRegistry()
        identities.register_type(MODULE_TYPE, authority=identities.root, can_issue=True, durable=False)
        authority = identities.issue(MODULE_TYPE, issuer=identities.root)
        return ToolEngine(identities), authority

    async def test_schema_keywords_are_refused_at_registration(self):
        engine, authority = self.engine()
        refused = {
            'uses_ref': ('$ref', {'type': 'object', 'properties': {'item': {'$ref': '#/item'}}}),
            'uses_any': ('anyOf', {'anyOf': [{'type': 'object', 'properties': {}}]}),
            'uses_one': ('oneOf', {'type': 'object', 'properties': {'choice': {'oneOf': [{'type': 'string'}]}}}),
            'uses_all': ('allOf', {'type': 'object', 'allOf': [{'type': 'object'}]}),
            'uses_not': ('not', {'type': 'object', 'properties': {'value': {'not': {'type': 'string'}}}}),
            'uses_null': ('null', {'type': 'object', 'properties': {'value': {'type': 'null'}}}),
        }

        class Listing:
            def __init__(self):
                self.id = 'schemas'
                self.authority = authority
                self.definitions = [ToolDefinition('echo', 'Echo', {'type': 'object', 'properties': {'text': {'type': 'string'}}})]
                self.definitions += [ToolDefinition(name, name, schema) for name, (_keyword, schema) in refused.items()]
                self.definitions.append(ToolDefinition('bad name', 'Nope', {'type': 'object', 'properties': {}}))

            def tools(self):
                return tuple(self.definitions)

            async def invoke(self, name, arguments):
                return arguments.get('text', '')

        refusals = engine.add_provider(Listing())
        by_name = {item.name: item for item in refusals}
        self.assertEqual(set(by_name), set(refused) | {'bad name'})
        for name, (keyword, _schema) in refused.items():
            self.assertEqual(by_name[name].code, 'invalid_schema')
            self.assertIn(keyword, by_name[name].message)
        self.assertEqual(by_name['bad name'].code, 'invalid_name')
        self.assertEqual([item.definition.name for item in engine.specs()], ['echo'])
        self.assertEqual(engine.refusals, refusals)

    async def test_refresh_keeps_replaces_and_retires_identities(self):
        engine, authority = self.engine()

        class Listing:
            def __init__(self):
                self.id = 'listing'
                self.authority = authority
                self.definitions = []

            def tools(self):
                return tuple(self.definitions)

            async def invoke(self, name, arguments):
                return name

        listing = Listing()
        output = {'type': 'object', 'properties': {'value': {'type': 'string'}}}
        listing.definitions.append(ToolDefinition(
            'echo', 'Echo', {'type': 'object', 'properties': {'text': {'type': 'string'}}}, output))
        self.assertEqual(engine.add_provider(listing), ())
        first = engine.specs()[0]
        self.assertEqual(first.definition.output, output)
        self.assertEqual(engine.identities.resolve(first.identity).issuer, authority)
        self.assertFalse(engine.identities.definition(TOOL_TYPE).can_issue)
        listing.definitions.append(ToolDefinition('hidden', 'Hidden', {'type': 'object', 'properties': {}}))
        self.assertEqual([item.definition.name for item in engine.specs()], ['echo'])
        engine.refresh(listing)
        names = [item.definition.name for item in engine.specs()]
        self.assertEqual(names, ['echo', 'hidden'])
        self.assertEqual(engine.specs()[0].identity, first.identity)
        hidden = engine.specs()[1].identity
        listing.definitions[0] = ToolDefinition(
            'echo', 'Changed', {'type': 'object', 'properties': {'text': {'type': 'string'}}}, output)
        engine.refresh(listing)
        replaced = engine.specs()[0]
        self.assertNotEqual(replaced.identity, first.identity)
        self.assertEqual(replaced.definition.description, 'Changed')
        self.assertEqual(engine.identities.resolve(first.identity).state, 'retired')
        self.assertEqual(engine.identities.resolve(replaced.identity).state, 'active')
        self.assertEqual(engine.specs()[1].identity, hidden)
        listing.definitions.pop()
        engine.refresh(listing)
        self.assertEqual([item.identity for item in engine.specs()], [replaced.identity])
        self.assertEqual(engine.identities.resolve(hidden).state, 'retired')
        listing.definitions.clear()
        engine.refresh(listing)
        self.assertEqual(engine.specs(), ())
        self.assertEqual(engine.identities.resolve(replaced.identity).state, 'retired')

    async def test_two_providers_cannot_share_a_tool_name(self):
        engine, authority = self.engine()
        first = NativeTools('first', authority=authority)
        second = NativeTools('second', authority=authority)
        first.add(ToolDefinition('echo', 'From first'), lambda: 'first')
        second.add(ToolDefinition('echo', 'From second'), lambda: 'second')
        second.add(ToolDefinition('ping', 'Ping'), lambda: 'pong')
        self.assertEqual(engine.add_provider(first), ())
        refusals = engine.add_provider(second)
        self.assertEqual([(item.name, item.code) for item in refusals], [('echo', 'conflict')])
        self.assertEqual([(item.definition.name, item.definition.description) for item in engine.specs()],
                         [('echo', 'From first'), ('ping', 'Ping')])
        self.assertEqual((await engine.invoke('echo', {})).content, 'first')
        kept = engine.specs()[1].identity
        engine.remove_provider(first)
        self.assertEqual([item.definition.name for item in engine.specs()], ['ping'])
        self.assertEqual(engine.refresh(second), ())
        self.assertEqual([item.definition.name for item in engine.specs()], ['ping', 'echo'])
        self.assertEqual(engine.specs()[0].identity, kept)
        self.assertEqual(engine.specs()[1].definition.description, 'From second')

    async def test_invalid_arguments_do_not_run_the_tool(self):
        engine, authority = self.engine()
        calls = []
        seen = []
        schema = {
            'type': 'object',
            'additionalProperties': False,
            'required': ['name', 'count'],
            'properties': {
                'name': {'type': 'string', 'enum': ['a', 'b']},
                'count': {'type': 'integer'},
                'ratio': {'type': 'number'},
                'flag': {'type': 'boolean'},
                'tags': {'type': 'array', 'items': {'type': 'string'}},
                'meta': {'type': 'object', 'additionalProperties': False, 'properties': {'note': {'type': 'string'}}},
            },
        }
        tools = NativeTools('checked', authority=authority)
        tools.add(ToolDefinition('store', 'Store', schema, hints=ToolHints(destructive=True)),
                  lambda **kwargs: calls.append(kwargs) or 'stored')
        engine.add_provider(tools)
        registered = engine.specs()[0]
        engine.gate = lambda tool, arguments, call: seen.append((tool.identity, dict(arguments), call)) or True
        valid = {'name': 'a', 'count': 2, 'ratio': 1.5, 'flag': False, 'tags': ['x'], 'meta': {'note': 'n'}}
        result = await engine.invoke('store', valid)
        self.assertEqual(result.code, 'ok')
        self.assertEqual(calls, [valid])
        self.assertTrue(registered.definition.hints.destructive)
        self.assertEqual(engine.identities.resolve(result.identity).state, 'retired')
        cases = [
            ({'count': 2}, 'Missing required arguments: name.'),
            ({'name': 'a', 'count': True}, 'count must be an integer.'),
            ({'name': 'a', 'count': 1, 'extra': True}, 'Unexpected arguments: extra.'),
            ({'name': 'c', 'count': 1}, 'name must be one of: "a", "b".'),
            ({'name': 'a', 'count': 1, 'tags': [1]}, 'tags[0] must be a string.'),
            ({'name': 'a', 'count': 1, 'meta': {'note': 'n', 'extra': 1}}, 'Unexpected arguments: meta.extra.'),
        ]
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                before = len(calls)
                outcome = await engine.invoke('store', arguments)
                self.assertEqual(outcome.code, 'invalid_arguments')
                self.assertIn(expected, outcome.content)
                self.assertEqual(len(calls), before)
                self.assertEqual(len(seen), 1)
                link = engine.identities.related(outcome.identity, 'invokes')
                self.assertEqual((link[0].source, link[0].relation, link[0].target),
                                 (outcome.identity, 'invokes', registered.identity))
                self.assertEqual(engine.identities.resolve(outcome.identity).state, 'retired')

    async def test_gate_denial_does_not_run_the_tool(self):
        engine, authority = self.engine()
        calls = []
        tools = NativeTools('gated', authority=authority)
        tools.add(ToolDefinition('echo', 'Echo', {
            'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text'],
        }), lambda text: calls.append(text) or text)
        engine.add_provider(tools)
        registered = engine.specs()[0]

        def deny(tool, arguments, call):
            self.assertEqual(tool.identity, registered.identity)
            self.assertEqual(arguments, {'text': 'hi'})
            self.assertEqual(engine.identities.resolve(call).state, 'active')
            return False

        engine.gate = deny
        result = await engine.invoke('echo', {'text': 'hi'})
        self.assertEqual((result.code, result.is_error, calls), ('denied', True, []))
        self.assertIn('denied', result.content)
        self.assertEqual(engine.identities.resolve(result.identity).state, 'retired')

    async def test_call_identity_resolves_and_is_retired(self):
        engine, authority = self.engine()
        tools = NativeTools('calls', authority=authority)
        tools.add(ToolDefinition('echo', 'Echo', {
            'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text'],
        }), lambda text: text)
        engine.add_provider(tools)
        registered = engine.specs()[0]
        seen = {}

        async def allow(tool, arguments, call):
            record = engine.identities.resolve(call)
            seen['record'] = record
            seen['arguments'] = dict(arguments)
            seen['tool'] = tool.identity
            seen['links'] = engine.identities.related(call, 'invokes')
            return True

        engine.gate = allow
        result = await engine.invoke('echo', {'text': 'hi'})
        self.assertEqual((result.content, result.code), ('hi', 'ok'))
        self.assertIs(result.identity, seen['record'].identity)
        self.assertEqual((seen['record'].state, seen['record'].type_id, seen['record'].issuer),
                         ('active', CALL_TYPE, authority))
        self.assertEqual(seen['arguments'], {'text': 'hi'})
        self.assertEqual(seen['tool'], registered.identity)
        self.assertEqual([(item.source, item.relation, item.target) for item in seen['links']],
                         [(result.identity, 'invokes', registered.identity)])
        finished = engine.identities.resolve(result.identity)
        self.assertEqual((finished.state, finished.type_id), ('retired', CALL_TYPE))
        self.assertEqual(engine.identities.resolve(registered.identity).state, 'active')
        self.assertFalse(engine.identities.definition(CALL_TYPE).can_issue)
        self.assertFalse(engine.identities.definition(CALL_TYPE).durable)

        async def explode():
            raise RuntimeError('nope')

        tools.add(ToolDefinition('explode', 'Explode'), explode)
        engine.refresh(tools)
        failed = await engine.invoke('explode', {})
        self.assertEqual(failed.code, 'failed')
        self.assertIn('nope', failed.content)
        self.assertEqual(engine.identities.resolve(failed.identity).state, 'retired')

        async def hang():
            await asyncio.sleep(2)

        tools.add(ToolDefinition('hang', 'Hang'), hang)
        engine.refresh(tools)
        engine.timeout = 0.05
        timed = await engine.invoke('hang', {})
        self.assertEqual(timed.code, 'timed_out')
        self.assertEqual(engine.identities.resolve(timed.identity).state, 'retired')

    async def test_long_results_are_capped(self):
        engine, authority = self.engine()
        engine.max_result = 4
        tools = NativeTools('capped', authority=authority)
        tools.add(ToolDefinition('echo', 'Echo', {
            'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text'],
        }), lambda text: text)
        engine.add_provider(tools)
        result = await engine.invoke('echo', {'text': 'hello'})
        self.assertEqual(result.code, 'ok')
        self.assertTrue(result.content.startswith('hell'))
        self.assertTrue(result.content.endswith('[Result truncated.]'))

    async def test_get_current_time_is_marked_read_only(self):
        engine, authority = self.engine()
        tools = system_tools()
        tools.authority = authority
        self.assertEqual(engine.add_provider(tools), ())
        registered = engine.specs()[0]
        self.assertEqual(registered.definition.name, 'get_current_time')
        self.assertTrue(registered.definition.hints.read_only)
        self.assertFalse(registered.definition.hints.destructive)
        result = await engine.invoke('get_current_time', {'timezone': 'UTC'})
        self.assertEqual(result.code, 'ok')
        self.assertEqual(json.loads(result.content)['timezone'], 'UTC')
        invalid = await engine.invoke('get_current_time', {'timezone': 1})
        self.assertEqual(invalid.code, 'invalid_arguments')
        unknown = await engine.invoke('get_current_time', {'timezone': 'Not/AZone'})
        self.assertEqual(unknown.code, 'failed')
        self.assertIn('Unknown time zone', unknown.content)

    def test_bind_keeps_the_first_tool_registrar(self):
        identities = IdentityRegistry()
        identities.register_type(MODULE_TYPE, authority=identities.root, can_issue=True, durable=False)
        registrar = identities.issue(MODULE_TYPE, issuer=identities.root)
        identities.register_type(TOOL_TYPE, authority=registrar, can_issue=False, durable=False)
        identities.register_type(CALL_TYPE, authority=registrar, can_issue=False, durable=False)
        engine = ToolEngine()
        engine.bind(identities)
        other = ToolEngine()
        other.bind(identities)
        self.assertIs(engine.identities, identities)
        self.assertIs(other.identities, identities)
        self.assertEqual(identities.definition(TOOL_TYPE).registrar, registrar)
        self.assertEqual(identities.definition(CALL_TYPE).registrar, registrar)
        self.assertFalse(identities.definition(TOOL_TYPE).can_issue)
        self.assertFalse(identities.definition(CALL_TYPE).durable)

    def test_bind_rejects_a_tool_type_that_can_issue_or_is_durable(self):
        for type_id in (TOOL_TYPE, CALL_TYPE):
            for can_issue, durable in ((True, False), (False, True), (True, True)):
                identities = IdentityRegistry()
                identities.register_type(type_id, authority=identities.root, can_issue=can_issue, durable=durable)
                engine = ToolEngine()
                previous = engine.identities
                with self.subTest(type_id=type_id, can_issue=can_issue, durable=durable):
                    with self.assertRaises(ToolError) as caught:
                        engine.bind(identities)
                    self.assertEqual(caught.exception.code, 'conflict')
                    self.assertIs(engine.identities, previous)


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
