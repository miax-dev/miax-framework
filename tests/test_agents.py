import asyncio
import sys
import unittest

from miax.agents import claude_code, AdvisoryLimits, AgentProfile, AgentRuntime, ModelChoice, ProfileRegistry, Responder
from miax.agents.agent import render_window
from miax.context import ContextService, InMemoryStore, NewEntry, assemble
from miax.neural import Capabilities, NeuralEngine
from miax.neural.providers.contracts import ModelConnection
from miax.neural.text.messages import ToolCall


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

    async def runtime(self, scripts, *profiles):
        self.provider = Scripted(scripts)
        engine = NeuralEngine({'test': ModelConnection('test', 'Test', 'controlled', self.provider)})
        runtime = AgentRuntime(engine, self.contexts, ProfileRegistry(profiles))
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


if __name__ == '__main__':
    unittest.main()
