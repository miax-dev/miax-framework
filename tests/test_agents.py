import asyncio
import sys
import unittest

from miax.agents import (
    AGENTS, AgentError, AgentOutput, Agents, AgentsModule, Helper, agent_tools, claude_code, copilot_cli,
    parse_copilot,
)
from miax.core import ContractRegistry, ModuleManager
from miax.neural import Capabilities, ModelChoice, NeuralEngine, NeuralModel
from miax.neural.providers.contracts import ModelConnection
from miax.neural.text.messages import ToolCall
from miax.tasks import TaskEngine, TaskEngineModule
from miax.tools import NativeTools, ToolEngine, ToolInvocationContext


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    async def discover(self):
        return ()

    async def capabilities(self, model):
        return Capabilities({'text.generate': 'supported'}, features={'tools': 'supported', 'streaming': 'supported'})

    async def generate(self, messages, *, model, tools, settings, stream):
        self.seen.append((list(messages), [tool.name for tool in tools]))
        for part in self.replies.pop(0):
            yield part


class Fake:
    """An agent that answers from a script and can be held at a gate."""

    def __init__(self, id='fake', outputs=None, gate=None, ready=True):
        self.id, self.name, self.description = id, id.title(), f'{id} agent'
        self.outputs = outputs or [[AgentOutput('session', 's1'), AgentOutput('text', 'Working.'),
                                    AgentOutput('result', 'Done.')]]
        self.gate, self.ready, self.calls = gate, ready, []

    def available(self):
        return self.ready

    async def run(self, instruction, *, session=None, cwd=None, model=None):
        self.calls.append((instruction, session, cwd))
        if self.gate is not None:
            await self.gate.wait()
        for output in self.outputs.pop(0) if self.outputs else []:
            yield output


def script_command(lines):
    import json
    return [sys.executable, '-c', 'import json\nfor line in %r: print(json.dumps(line))' % lines]


class AgentsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tasks = TaskEngine()
        self.addAsyncCleanup(self.tasks.close)

    def service(self, *agents):
        service = Agents(self.tasks, agents)
        self.addAsyncCleanup(service.close)
        self.reports = []
        service.subscribe(self.reports.append)
        return service

    async def test_a_delegation_runs_as_a_task_and_reports_its_result(self):
        agents = self.service(Fake())
        record = agents.delegate('fake', 'Fix the bug.', conversation='chat:1')
        self.assertEqual(self.tasks.info(record.task_id).kind, 'agent')
        self.assertEqual(await self.tasks.wait(record.task_id), 'Done.')
        done = agents.delegation(record.id)
        self.assertEqual((done.status, done.result, done.session), ('completed', 'Done.', 's1'))
        self.assertEqual([report.id for report in self.reports], [record.id])
        self.assertEqual([entry.role for entry in agents.transcript(record.id)], ['instruction', 'text', 'result'])
        self.assertEqual(agents.delegations(conversation='chat:1'), (done,))

    async def test_a_finished_delegation_continues_its_session(self):
        fake = Fake(outputs=[[AgentOutput('session', 's1'), AgentOutput('result', 'One.')],
                             [AgentOutput('result', 'Two.')]])
        agents = self.service(fake)
        record = agents.delegate('fake', 'First.')
        await self.tasks.wait(record.task_id)
        again = agents.send(record.id, 'Second.')
        self.assertNotEqual(again.task_id, record.task_id)
        self.assertEqual(await self.tasks.wait(again.task_id), 'Two.')
        self.assertEqual(fake.calls[1], ('Second.', 's1', None))

    async def test_messages_to_a_running_delegation_are_handled_next(self):
        gate = asyncio.Event()
        fake = Fake(gate=gate, outputs=[[AgentOutput('result', 'One.')], [AgentOutput('result', 'Two.')]])
        agents = self.service(fake)
        record = agents.delegate('fake', 'First.')
        await asyncio.sleep(0)
        self.assertEqual(agents.send(record.id, 'Also this.').task_id, record.task_id)
        gate.set()
        self.assertEqual(await self.tasks.wait(record.task_id), 'Two.')
        self.assertEqual([call[0] for call in fake.calls], ['First.', 'Also this.'])

    async def test_stopping_and_failures_are_reported(self):
        gate = asyncio.Event()
        agents = self.service(Fake(gate=gate), Fake('broken', outputs=[[AgentOutput('error', 'No access.')]]))
        running = agents.delegate('fake', 'Wait.')
        await asyncio.sleep(0)
        stopped = await agents.stop(running.id)
        self.assertEqual((stopped.status, stopped.error), ('stopped', 'stopped'))
        failed = agents.delegate('broken', 'Try.')
        with self.assertRaises(Exception):
            await self.tasks.wait(failed.task_id)
        self.assertEqual(agents.delegation(failed.id).error, 'No access.')
        self.assertEqual([report.status for report in self.reports], ['stopped', 'failed'])

    async def test_only_available_agents_are_offered(self):
        agents = self.service(Fake(), Fake('missing', ready=False))
        self.assertEqual([info.id for info in agents.available()], ['fake'])
        with self.assertRaises(AgentError) as raised:
            agents.delegate('missing', 'Go.')
        self.assertEqual(raised.exception.code, 'unavailable')
        with self.assertRaises(AgentError):
            agents.delegate('nobody', 'Go.')

    async def test_delegations_are_children_of_the_reply_that_started_them(self):
        agents = self.service(Fake(gate=asyncio.Event()))
        reply = self.tasks.start('reply', 'reply', lambda control: asyncio.Event().wait())
        tools = ToolEngine()
        tools.add_provider(agent_tools(agents))
        context = ToolInvocationContext(task_id=reply.id, conversation_id='chat:1')
        result = await tools.invoke('delegate', {'agent': 'fake', 'instruction': 'Go.'}, context=context)
        self.assertFalse(result.is_error, result.content)
        (record,) = agents.delegations()
        self.assertEqual((record.parent_task, record.conversation), (reply.id, 'chat:1'))
        self.assertEqual(self.tasks.info(reply.id).children, (record.task_id,))
        listing = await tools.invoke('list_delegations', {}, context=context)
        self.assertIn(record.id, listing.content)
        await self.tasks.stop(reply.id)
        self.assertEqual(agents.delegation(record.id).status, 'stopped')

    async def test_a_helper_runs_the_tool_loop_without_agent_tools(self):
        tools = ToolEngine()
        notes = NativeTools('notes')
        notes.tool('note', 'Note.')(lambda: 'noted')
        tools.add_provider(notes)
        provider = Scripted([[ToolCall('c1', 'note', {})], ['Summary.'], ['Again.']])
        model = NeuralModel(NeuralEngine({'test': ModelConnection('test', 'Test', 'controlled', provider)}),
                            ModelChoice('test', 'small'))
        helper = Helper('summarizer', 'Summarizer', 'Summarizes.', 'You summarize.', tools=tools, model=lambda: model)
        agents = self.service(helper)
        tools.add_provider(agent_tools(agents))
        record = agents.delegate('summarizer', 'Summarize X.')
        self.assertEqual(await self.tasks.wait(record.task_id), 'Summary.')
        self.assertEqual(provider.seen[0][1], ['note'])
        again = agents.send(record.id, 'And Y?')
        await self.tasks.wait(again.task_id)
        self.assertEqual([message.role for message in provider.seen[2][0]],
                         ['system', 'user', 'assistant', 'tool', 'assistant', 'user'])

    async def test_helper_resolves_explicit_model_and_keeps_it_for_followups(self):
        tools = ToolEngine()
        default = Scripted([['Default.']])
        selected = Scripted([['First.'], ['Second.']])
        engine = NeuralEngine({
            'default': ModelConnection('default', 'Default', 'controlled', default),
            'chosen': ModelConnection('chosen', 'Chosen', 'controlled', selected),
        })
        resolved = []

        def resolve(name):
            resolved.append(name)
            if name != 'chosen/model':
                raise ValueError('Unknown model.')
            return NeuralModel(engine, ModelChoice('chosen', 'model'))

        helper = Helper('helper', 'Helper', 'Helps.', 'Help.', tools=tools,
                        model=NeuralModel(engine, ModelChoice('default', 'model')), resolve_model=resolve)
        agents = self.service(helper)
        self.assertTrue(agents.available()[0].supports_model_selection)
        record = agents.delegate('helper', 'Do this.', model='chosen/model')
        self.assertEqual(await self.tasks.wait(record.task_id), 'First.')
        again = agents.send(record.id, 'And this.')
        self.assertEqual(await self.tasks.wait(again.task_id), 'Second.')
        self.assertEqual(resolved, ['chosen/model', 'chosen/model'])
        self.assertEqual(default.seen, [])
        unsupported = Helper('fixed', 'Fixed', 'Fixed model.', 'Help.', tools=tools,
                             model=NeuralModel(engine, ModelChoice('default', 'model')))
        agents.add(unsupported)
        with self.assertRaises(AgentError) as error:
            agents.delegate('fixed', 'Do this.', model='chosen/model')
        self.assertEqual(error.exception.code, 'model_unsupported')
        invalid = agents.delegate('helper', 'Do this.', model='unknown')
        with self.assertRaises(Exception):
            await self.tasks.wait(invalid.task_id)
        self.assertEqual(default.seen, [])

    async def test_helper_chooses_model_by_needs_asynchronously(self):
        from miax.agents import ModelNeeds

        tools = ToolEngine()
        chosen = Scripted([['Done.']])
        engine = NeuralEngine({'chosen': ModelConnection('chosen', 'Chosen', 'controlled', chosen)})
        seen = []

        async def resolve(needs):
            seen.append(needs)
            return NeuralModel(engine, ModelChoice('chosen', 'model'))

        helper = Helper('helper', 'Helper', 'Helps.', 'Help.', tools=tools,
                        model=NeuralModel(engine, ModelChoice('chosen', 'model')), resolve_needs=resolve)
        agents = self.service(helper)
        tools.add_provider(agent_tools(agents))
        self.assertTrue(agents.available()[0].supports_model_requirements)
        result = await tools.invoke('delegate', {'agent': 'helper', 'instruction': 'Do this.',
                                                 'task_area': 'coding', 'minimum_strength': .6},
                                    context=ToolInvocationContext())
        self.assertFalse(result.is_error, result.content)
        (record,) = agents.delegations()
        self.assertEqual(agents.delegation(record.id).needs, ModelNeeds('coding', .6))
        self.assertEqual(await self.tasks.wait(record.task_id), 'Done.')
        self.assertEqual(seen, [ModelNeeds('coding', .6)])
        with self.assertRaises(AgentError) as error:
            agents.delegate('helper', 'Do this.', model='x', needs=ModelNeeds('coding'))
        self.assertEqual(error.exception.code, 'invalid_model')
        with self.assertRaises(AgentError):
            ModelNeeds(minimum_strength=2)
        agents.add(Helper('fixed', 'Fixed', 'Fixed.', 'Help.', tools=tools,
                          model=NeuralModel(engine, ModelChoice('chosen', 'model'))))
        with self.assertRaises(AgentError) as error:
            agents.delegate('fixed', 'Do this.', needs=ModelNeeds('coding'))
        self.assertEqual(error.exception.code, 'model_unsupported')

    async def test_command_agents_parse_their_output(self):
        claude = claude_code(executable=sys.executable)
        claude.command = lambda task, session, model: script_command([
            {'type': 'system', 'subtype': 'init', 'session_id': 's1'},
            {'type': 'assistant', 'message': {'content': [{'type': 'tool_use', 'name': 'Edit', 'input': {}}]}},
            {'type': 'result', 'result': 'Fixed the bug.', 'session_id': 's1'}])
        agents = self.service(claude)
        record = agents.delegate('claude-code', 'Fix the bug.')
        self.assertEqual(await self.tasks.wait(record.task_id), 'Fixed the bug.')
        self.assertEqual(agents.delegation(record.id).session, 's1')
        self.assertEqual([entry.role for entry in agents.transcript(record.id)], ['instruction', 'tool', 'result'])
        self.assertFalse(copilot_cli(executable='definitely-not-installed-miax').available())

    def test_copilot_output_is_parsed(self):
        lines = [{'type': 'session.start', 'data': {'sessionId': 'abc'}},
                 {'type': 'session.mcp_server_status_changed', 'data': {}, 'ephemeral': True},
                 {'type': 'assistant.message', 'data': {'content': '', 'toolRequests': [
                     {'name': 'bash', 'arguments': {'command': 'ls'}}]}},
                 {'type': 'assistant.message', 'data': {'content': 'OK', 'toolRequests': []}},
                 {'type': 'session.error', 'data': {'message': 'Model unavailable'}},
                 {'type': 'result', 'data': {}}]
        outputs = [output for line in lines for output in parse_copilot(line)]
        self.assertEqual([(output.kind, output.text) for output in outputs],
                         [('session', 'abc'), ('tool', 'bash'), ('text', 'OK'), ('error', 'Model unavailable'),
                          ('result', '')])
        command = copilot_cli().command('Fix it', 'abc', None)
        self.assertEqual(command[:5], ['copilot', '-p', 'Fix it', '--output-format', 'json'])
        self.assertIn('--resume', command)

    async def test_model_selection_waits_for_host_approval_and_remains_pinned_on_resume(self):
        fake = Fake(outputs=[[AgentOutput('session', 's1'), AgentOutput('result', 'One.')],
                             [AgentOutput('result', 'Two.')]])
        fake.supports_model_selection = True
        seen = []
        original = fake.run

        async def run(instruction, *, session=None, cwd=None, model=None):
            seen.append(model)
            async for event in original(instruction, session=session, cwd=cwd, model=model):
                yield event
        fake.run = run
        agents = Agents(self.tasks, [fake], requires_approval=lambda agent, model: True)
        self.addAsyncCleanup(agents.close)
        record = agents.delegate('fake', 'First.', model='specific-model')
        await asyncio.sleep(.01)
        self.assertEqual(self.tasks.info(record.task_id).paused_for, 'agent_spending_approval')
        self.assertEqual(seen, [])
        self.assertTrue(self.tasks.resume(record.task_id))
        await self.tasks.wait(record.task_id)
        again = agents.send(record.id, 'Continue.')
        await asyncio.sleep(.01)
        self.assertEqual(self.tasks.info(again.task_id).paused_for, 'agent_spending_approval')
        self.tasks.resume(again.task_id)
        await self.tasks.wait(again.task_id)
        self.assertEqual(seen, ['specific-model', 'specific-model'])

    async def test_unsupported_model_and_declined_approval_never_run_agent(self):
        fake = Fake()
        agents = Agents(self.tasks, [fake], requires_approval=lambda agent, model: True)
        self.addAsyncCleanup(agents.close)
        with self.assertRaises(AgentError) as caught:
            agents.delegate('fake', 'First.', model='m')
        self.assertEqual(caught.exception.code, 'model_unsupported')
        record = agents.delegate('fake', 'First.')
        await asyncio.sleep(.01)
        self.tasks.resume(record.task_id, False)
        with self.assertRaises(Exception):
            await self.tasks.wait(record.task_id)
        self.assertEqual(fake.calls, [])

    async def test_queued_agent_instructions_require_fresh_approval(self):
        gate = asyncio.Event()
        fake = Fake(gate=gate, outputs=[[AgentOutput('result', 'One.')], [AgentOutput('result', 'Two.')]])
        agents = Agents(self.tasks, [fake], requires_approval=lambda agent, model: True)
        self.addAsyncCleanup(agents.close)
        record = agents.delegate('fake', 'First.')
        await asyncio.sleep(.01)
        first_id = self.tasks.info(record.task_id).metadata['approval_id']
        self.tasks.resume(record.task_id)
        await asyncio.sleep(.01)
        agents.send(record.id, 'More work.')
        gate.set()
        for _ in range(100):
            info = self.tasks.info(record.task_id)
            if info.paused_for and info.metadata['approval_id'] != first_id:
                break
            await asyncio.sleep(.01)
        self.assertEqual(len(fake.calls), 1)
        self.assertNotEqual(info.metadata['approval_id'], first_id)
        self.tasks.resume(record.task_id)
        await self.tasks.wait(record.task_id)
        self.assertEqual(len(fake.calls), 2)

    def test_external_adapters_forward_models_as_single_arguments(self):
        from miax.agents import codex, openhands
        for agent in (claude_code(), codex(), copilot_cli()):
            self.assertIn('--model=provider/model', agent.command('work', 'session', 'provider/model'))
        self.assertFalse(openhands().supports_model_selection)

    async def test_the_module_provides_agents_and_tools(self):
        registry = ContractRegistry()
        manager = ModuleManager(registry)
        manager.add(TaskEngineModule())
        module = AgentsModule(lambda context: [Fake()])
        manager.add(module)
        await manager.start()
        self.assertIs(registry.first(AGENTS), module.agents)
        self.assertEqual([info.id for info in module.agents.available()], ['fake'])
        await manager.stop()
        self.assertIsNone(module.agents)


if __name__ == '__main__':
    unittest.main()
