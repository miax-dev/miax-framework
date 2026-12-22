import asyncio
import sys
import unittest

from miax.agents import claude_code, AdvisoryLimits, AgentError, AgentProfile, AgentRuntime, ModelChoice, ProfileRegistry, Responder
from miax.agents.agent import render_window
from miax.context import ContextService, InMemoryStore, NewEntry, assemble, context_tools
from miax.neural import Capabilities, NeuralEngine
from miax.neural.providers.contracts import ModelConnection
from miax.neural.text.messages import ToolCall
from miax.tools import NativeTools, ScopedTools, ToolDefinition, ToolEngine


class Scripted:
    """Replies from per-model scripts; each reply is a list of text chunks and tool calls."""

    def __init__(self, scripts):
        self.scripts = {model: list(replies) for model, replies in scripts.items()}
        self.seen = []

    async def discover(self):
        return ()

    async def capabilities(self, model):
        return Capabilities({'text.generate': 'supported'}, features={'tools': 'supported', 'streaming': 'supported'})

    async def generate(self, messages, *, model, tools, settings, stream):
        self.seen.append((model, messages, [tool.name for tool in tools]))
        for part in self.scripts[model].pop(0):
            yield part


def profile(id, model, **changes):
    return AgentProfile(id, id.title(), f'You are {id}.', ModelChoice('test', model), **changes)


class AgentRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.contexts = ContextService(InMemoryStore(), device='test')
        self.events = []

    async def runtime(self, scripts, *profiles, scoped=()):
        self.provider = Scripted(scripts)
        engine = NeuralEngine({'test': ModelConnection('test', 'Test', 'controlled', self.provider)})
        runtime = AgentRuntime(engine, self.contexts, ProfileRegistry(profiles), tools=ToolEngine())
        for provider in (context_tools(self.contexts), runtime.tool_provider, *scoped):
            runtime.tools.add_provider(provider)
        runtime.subscribe(self.events.append)
        await runtime.open()
        self.addAsyncCleanup(runtime.close)
        return runtime

    def kinds(self, agent_id, kind):
        return [event.data for event in self.events if event.agent_id == agent_id and event.kind == kind]

    async def test_tool_loop_writes_to_shared_context(self):
        runtime = await self.runtime({'main': [
            ['Noting that.', ToolCall('c1', 'remember', {'content': 'The user likes jazz.'})],
            ['Done, I will remember.'],
        ]}, profile('main', 'main'))
        agent = await runtime.start('main', id='main')
        runtime.send('main', 'I like jazz.')
        await agent.idle()
        self.assertEqual([memory.content for memory in await self.contexts.memories()], ['The user likes jazz.'])
        history = await self.contexts.history(agent.context_id)
        self.assertEqual([entry.role for entry in history], ['user', 'assistant', 'tool', 'assistant'])
        messages = render_window('x', await assemble(self.contexts, agent.context_id))
        self.assertEqual(messages[2].tool_calls[0].id, messages[3].tool_call_id)
        self.assertEqual(self.kinds('main', 'message')[-1], {'text': 'Done, I will remember.', 'final': True})

    async def test_only_offered_providers_supply_tool_guidance(self):
        allowed = NativeTools('allowed', guidance='Use only recorded ownership.')
        allowed.tool('inspect', 'Inspect state.')(lambda: {})
        hidden = NativeTools('hidden', guidance='Hidden provider instruction.')
        hidden.tool('hidden', 'Hidden.')(lambda: {})
        runtime = await self.runtime({'main': [['First.'], ['Second.']]},
                                     profile('main', 'main', tools=('allowed:*',)), scoped=(allowed, hidden))
        agent = await runtime.start('main', id='main')
        runtime.send('main', 'Inspect.')
        await agent.idle()
        instructions = self.provider.seen[-1][1][0].content
        self.assertIn('Use only recorded ownership.', instructions)
        self.assertNotIn('Hidden provider instruction.', instructions)
        runtime.tools.remove_provider(allowed)
        runtime.send('main', 'Again.')
        await agent.idle()
        self.assertNotIn('Use only recorded ownership.', self.provider.seen[-1][1][0].content)

    async def test_all_internal_tools_use_the_engine_with_caller_context(self):
        host_tools = ScopedTools('host.tools')

        @host_tools.tool('host_tool', 'Read caller context.')
        def host_tool(scope):
            return {'agent': scope['agent_id'], 'context': scope['context_id']}

        runtime = await self.runtime({'main': [[
            ToolCall('bad', 'recall', {'query': 'music', 'limit': 0}),
            ToolCall('memory', 'remember', {'content': 'This must not be stored.'}),
            ToolCall('agents', 'list_agents', {}),
            ToolCall('host', 'host_tool', {}),
        ], ['Finished.']]}, profile('main', 'main'), scoped=(host_tools,))
        seen = []

        def gate(tool, arguments, call, context):
            seen.append((tool.provider_id, tool.name, context))
            return tool.name != 'remember'

        runtime.tools.context_gate = gate
        agent = await runtime.start('main', id='main')
        runtime.send('main', 'Please inspect things.', request_id='request-1',
                     data={'origin': {'interface': 'chat', 'device': 'laptop'}})
        await agent.idle()

        self.assertEqual(await self.contexts.memories(), ())
        self.assertEqual([(provider, name) for provider, name, _ in seen],
                         [('miax.context.tools', 'remember'), ('miax.agents', 'list_agents'),
                          ('host.tools', 'host_tool')])
        for _, _, context in seen:
            self.assertEqual((context.agent_id, context.context_id, context.request_id),
                             ('main', agent.context_id, 'request-1'))
            self.assertEqual((context.inputs[0].role, context.inputs[0].sender, context.inputs[0].content,
                              context.inputs[0].interface, context.inputs[0].device),
                             ('user', 'user', 'Please inspect things.', 'chat', 'laptop'))
        results = {event['name']: event for event in self.kinds('main', 'tool_result')}
        self.assertEqual(results['recall']['code'], 'invalid_arguments')
        self.assertEqual(results['remember']['code'], 'denied')
        self.assertEqual(results['list_agents']['code'], 'ok')
        self.assertEqual(results['host_tool']['code'], 'ok')
        self.assertIn(agent.context_id, results['host_tool']['content'])

    async def test_independent_agents_keep_caller_context_separate(self):
        runtime = await self.runtime({
            'one': [[ToolCall('one-call', 'remember', {'content': 'First.'})], ['Done.']],
            'two': [[ToolCall('two-call', 'remember', {'content': 'Second.'})], ['Done.']],
        }, profile('one', 'one'), profile('two', 'two'))
        seen = []
        runtime.tools.context_gate = lambda tool, arguments, call, context: seen.append(
            (context.agent_id, context.context_id, context.request_id, context.inputs[0].content)) or True
        first = await runtime.start('one', id='one')
        second = await runtime.start('two', id='two')
        runtime.send('one', 'First request', request_id='r1')
        runtime.send('two', 'Second request', request_id='r2')
        await asyncio.gather(first.idle(), second.idle())
        self.assertCountEqual(seen, [('one', first.context_id, 'r1', 'First request'),
                                     ('two', second.context_id, 'r2', 'Second request')])

    async def test_without_tool_engine_automatic_context_still_works(self):
        provider = Scripted({'main': [['Hello.']]})
        neural = NeuralEngine({'test': ModelConnection('test', 'Test', 'controlled', provider)})
        runtime = AgentRuntime(neural, self.contexts, ProfileRegistry((profile('main', 'main'),)))
        await runtime.open()
        self.addAsyncCleanup(runtime.close)
        agent = await runtime.start('main', id='main')
        self.assertEqual(runtime.tool_specs(agent), [])
        runtime.send('main', 'Hello.')
        await agent.idle()
        self.assertEqual([entry.role for entry in await self.contexts.history(agent.context_id)],
                         ['user', 'assistant'])
        self.assertEqual(provider.seen[0][2], [])

    async def test_agent_can_stop_itself_from_a_tool(self):
        runtime = await self.runtime({'main': [[ToolCall('stop', 'stop_agent', {'agent_id': 'main'})]]},
                                     profile('main', 'main'))
        agent = await runtime.start('main', id='main')
        runtime.send('main', 'Stop.')
        await asyncio.wait_for(agent._task, timeout=1)
        self.assertEqual(agent.status, 'stopped')
        self.assertIsNone(await self.contexts.writer(agent.context_id))
        self.assertEqual(self.kinds('main', 'tool_result')[-1]['content'], 'Stop requested.')

    async def test_child_can_stop_its_ancestor_subtree_from_a_tool(self):
        runtime = await self.runtime({'worker': [[ToolCall('stop', 'stop_agent', {'agent_id': 'main'})]]},
                                     profile('main', 'main'), profile('worker', 'worker'))
        main = await runtime.start('main', id='main')
        child = await runtime.start('worker', id='child', parent_id='main')
        runtime.send('child', 'Stop the tree.')
        await asyncio.wait_for(child._task, timeout=1)
        self.assertEqual((main.status, child.status), ('stopped', 'stopped'))
        self.assertIsNone(await self.contexts.writer(main.context_id))
        self.assertIsNone(await self.contexts.writer(child.context_id))
        self.assertEqual(self.kinds('child', 'tool_result')[-1]['content'], 'Stop requested.')

    async def test_host_can_call_agent_stop_without_a_pending_turn(self):
        runtime = await self.runtime({}, profile('main', 'main'))
        agent = await runtime.start('main', id='main')
        result = await runtime.call_tool(agent, ToolCall('stop', 'stop_agent', {'agent_id': 'main'}))
        self.assertEqual((result.code, result.content), ('ok', 'Stopped.'))
        self.assertEqual(agent.status, 'stopped')
        self.assertIsNone(await self.contexts.writer(agent.context_id))

    async def test_agent_can_replace_itself_from_a_tool(self):
        runtime = await self.runtime({
            'main': [[ToolCall('replace', 'replace_agent', {'agent_id': 'main', 'profile': 'worker'})]],
        }, profile('main', 'main'), profile('worker', 'worker'))
        original = await runtime.start('main', id='main')
        runtime.send('main', 'Replace yourself.')
        await asyncio.wait_for(original._task, timeout=1)
        replacement = runtime.agents()[0]
        self.assertEqual(replacement.profile_id, 'worker')
        self.assertEqual(replacement.context_id, original.context_id)
        self.assertEqual(await self.contexts.writer(original.context_id), replacement.id)

    async def test_self_replacement_refuses_an_unknown_profile_before_deferring(self):
        runtime = await self.runtime({
            'main': [[ToolCall('replace', 'replace_agent', {'agent_id': 'main', 'profile': 'missing'})],
                     ['Could not replace.']],
        }, profile('main', 'main'))
        agent = await runtime.start('main', id='main')
        runtime.send('main', 'Replace yourself.')
        await agent.idle()
        self.assertEqual(agent.status, 'idle')
        self.assertEqual(self.kinds('main', 'tool_result')[-1]['code'], 'failed')
        self.assertIn('unknown_profile', self.kinds('main', 'tool_result')[-1]['content'])
        self.assertEqual(await self.contexts.writer(agent.context_id), agent.id)

    async def test_long_duplicate_tool_names_remain_distinct(self):
        runtime = await self.runtime({}, profile('main', 'main'))
        names = ('a' * 50 + 'one', 'a' * 50 + 'two')
        for owner in ('host.one', 'host.two'):
            tools = NativeTools(owner)
            for name in names:
                description = f'{owner}:{name}'
                tools.add(ToolDefinition(name, description), lambda description=description: description)
            runtime.tools.add_provider(tools)
        agent = await runtime.start('main', id='main')
        offered = [item for item in runtime.tool_specs(agent) if item.description.startswith('host.')]
        self.assertEqual(len({item.name for item in offered}), 4)
        for item in offered:
            result = await runtime.call_tool(agent, ToolCall('call', item.name, {}))
            self.assertEqual(result.content, item.description)

    async def test_sub_agent_reports_to_parent_and_subtree_stops(self):
        runtime = await self.runtime({
            'main': [[ToolCall('s', 'start_agent', {'task': 'Find the weather.', 'profile': 'worker'})],
                     ['Started a worker.'], ['It is sunny.']],
            'worker': [['Sunny, 21C.']],
        }, profile('main', 'main'), profile('worker', 'worker', can_spawn=False))
        main = await runtime.start('main', id='main')
        runtime.send('main', 'Weather?', request_id='weather-request')
        for _ in range(200):
            if self.kinds('main', 'message')[-1:] == [{'text': 'It is sunny.', 'final': True}]:
                break
            await asyncio.sleep(0.01)
        child = runtime.agent(main.children[0])
        child_context = await self.contexts.context(child.context_id)
        self.assertEqual(child_context.parent_id, main.context_id)
        self.assertNotIn('start_agent', next(tools for model, _, tools in self.provider.seen if model == 'worker'))
        reports = [entry for entry in await self.contexts.history(main.context_id) if entry.role == 'event']
        self.assertIn('Sunny, 21C.', reports[0].content)
        follow_up = next(event for event in self.events if event.agent_id == 'main'
                         and event.kind == 'message' and event.data.get('text') == 'It is sunny.')
        self.assertEqual(follow_up.request_id, 'weather-request')
        await runtime.stop('main')
        self.assertEqual(runtime.agents(), ())

    async def test_advisory_limit_pauses_until_answered(self):
        call = [ToolCall('l', 'list_agents', {})]
        runtime = await self.runtime({'main': [call, call, ['Finished.']]},
                                     profile('main', 'main', limits=AdvisoryLimits(max_steps=2)))
        agent = await runtime.start('main', id='main')
        runtime.send('main', 'Go.', request_id='limited-request')
        for _ in range(200):
            if agent.status == 'paused':
                break
            await asyncio.sleep(0.01)
        self.assertEqual(self.kinds('main', 'limit'), [{'limit': 'max_steps', 'steps': 2}])
        self.assertEqual(next(event.request_id for event in self.events if event.kind == 'limit'), 'limited-request')
        self.assertTrue(runtime.resume('main'))
        await agent.idle()
        self.assertEqual(self.kinds('main', 'message')[-1]['text'], 'Finished.')

    async def test_identified_requests_have_separate_events_and_are_not_batched(self):
        runtime = await self.runtime({'main': [['First.'], ['Second.']]}, profile('main', 'main'))
        agent = await runtime.start('main', id='main')
        runtime.send('main', 'First request', request_id='request-1')
        runtime.send('main', 'Second request', request_id='request-2')
        await agent.idle()
        messages = [event for event in self.events if event.kind == 'message']
        self.assertEqual([(event.request_id, event.data['text']) for event in messages],
                         [('request-1', 'First.'), ('request-2', 'Second.')])
        self.assertEqual(len(self.provider.seen), 2)

    async def test_origin_is_descriptive_data_not_a_delivery_address(self):
        context = await self.contexts.create_context('conversation', 'Conversation')
        await self.contexts.append(context.id, [NewEntry('user', 'Hello', data={'origin': {
            'interface': 'chat', 'device': 'laptop', 'capabilities': ['text'],
            'reply_to': 'private-route',
        }})])
        messages = render_window('Instructions', await assemble(self.contexts, context.id))
        self.assertIn('"interface": "chat"', messages[0].content)
        self.assertIn('"device": "laptop"', messages[0].content)
        self.assertNotIn('private-route', messages[0].content)
        self.assertEqual(messages[-1].content, 'Hello')

    async def test_fast_reply_then_silent_deep_agent(self):
        runtime = await self.runtime({'fast': [['Hi there!']], 'deep': [['<no-follow-up/>']]},
                                     profile('main', 'deep'))
        agent = await runtime.start('main', id='main')
        responder = Responder(runtime, 'main', fast=ModelChoice('test', 'fast'))
        self.assertEqual(await responder.respond('Hello', request_id='request-1'), 'Hi there!')
        await agent.idle()
        history = await self.contexts.history(agent.context_id)
        self.assertEqual([(entry.role, entry.author) for entry in history],
                         [('user', 'user'), ('assistant', 'fast-responder')])
        self.assertEqual(history[0].data['request_id'], 'request-1')
        self.assertTrue(self.kinds('main', 'message')[-1]['silent'])
        self.assertEqual([event.request_id for event in self.events if event.kind == 'message'],
                         ['request-1', 'request-1'])
        self.assertEqual(self.provider.seen[-1][1][-1].content, '[system] Continue as instructed above.')

    async def test_external_agent_is_mirrored_and_reports(self):
        lines = [{'type': 'system', 'subtype': 'init', 'session_id': 's1'},
                 {'type': 'assistant', 'message': {'content': [{'type': 'tool_use', 'name': 'Edit', 'input': {}}]}},
                 {'type': 'result', 'result': 'Fixed the bug.', 'session_id': 's1'}]
        script = 'import json\nfor line in %r: print(json.dumps(line))' % lines
        adapter = claude_code(executable=sys.executable)
        adapter.command = lambda task, session: [sys.executable, '-c', script]
        runtime = await self.runtime({'main': [['Thanks.']]}, profile('main', 'main'))
        runtime.adapters[adapter.id] = adapter
        main = await runtime.start('main', id='main')
        external = await runtime.start_external('claude-code', 'Fix the bug.', parent_id='main')
        await external.idle()
        await main.idle()
        self.assertEqual(external.session, 's1')
        roles = [entry.role for entry in await self.contexts.history(external.context_id)]
        self.assertEqual(roles, ['user', 'event', 'assistant'])
        item = await runtime.board.get(external.work_item_id)
        self.assertEqual((item.status, item.result), ('done', 'Fixed the bug.'))
        reports = [entry.content for entry in await self.contexts.history(main.context_id) if entry.role == 'event']
        self.assertEqual(len(reports), 1)
        self.assertIn('Fixed the bug.', reports[0])

    async def test_external_requests_are_correlated_individually(self):
        script = 'import json; print(json.dumps({"type": "result", "result": "Done."}))'
        adapter = claude_code(executable=sys.executable)
        adapter.command = lambda task, session: [sys.executable, '-c', script]
        runtime = await self.runtime({})
        external = await runtime.start_external(adapter, 'Initial task')
        await external.idle()
        runtime.send(external.id, 'First request', request_id='request-1')
        runtime.send(external.id, 'Second request', request_id='request-2')
        await external.idle()
        finals = [event for event in self.events
                  if event.agent_id == external.id and event.kind == 'message' and event.data.get('final')]
        self.assertEqual([event.request_id for event in finals], [None, 'request-1', 'request-2'])

    async def test_module_builds_the_runtime_from_the_registry_at_each_start(self):
        from miax.agents import AGENT_RUNTIME, AgentRuntimeModule
        from miax.context import CONTEXT_SERVICE, ContextServiceModule
        from miax.core import Core, CoreError
        from miax.neural import NEURAL_ENGINE
        from miax.neural.module import NeuralEngineModule
        from miax.tools import TOOL_ENGINE, TOOL_PROVIDER, ToolEngineModule

        engine = NeuralEngine({'test': ModelConnection('test', 'Test', 'controlled', Scripted({}))})
        built = []

        def factory(neural, contexts):
            built.append((neural, contexts))
            return AgentRuntime(neural, contexts)

        core = Core()
        core.modules.add(NeuralEngineModule(engine))
        core.modules.add(ToolEngineModule())
        core.modules.add(ContextServiceModule(ContextService(InMemoryStore(), device='test')))
        core.modules.add(AgentRuntimeModule(factory))
        await core.modules.start()
        self.addAsyncCleanup(core.modules.stop)
        runtime = core.registry.first(AGENT_RUNTIME)
        self.assertEqual(built, [(engine, core.registry.first(CONTEXT_SERVICE))])
        self.assertIs(runtime.tools, core.registry.first(TOOL_ENGINE))
        self.assertIn(runtime.tool_provider, core.registry.providers(TOOL_PROVIDER))
        await core.modules.restart_module('miax.agents')
        runtime = core.registry.first(AGENT_RUNTIME)
        self.assertEqual(len(built), 2)

        module = core.modules.module('miax.agents')
        self.assertFalse(module.in_use())
        await runtime.start(profile('main', 'main'), id='main')
        self.assertTrue(module.in_use())
        with self.assertRaises(CoreError) as error:
            await core.modules.replace_module('miax.agents', AgentRuntimeModule(factory))
        self.assertEqual(error.exception.code, 'module_busy')

if __name__ == '__main__':
    unittest.main()
