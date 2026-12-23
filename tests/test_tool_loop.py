import asyncio
import unittest

from miax.neural import Capabilities, ModelChoice, NeuralEngine, NeuralModel
from miax.neural.errors import ProviderError
from miax.neural.providers.contracts import ModelConnection
from miax.neural.text.messages import Message, ToolCall
from miax.tools import NativeTools, ToolEngine, ToolInvocationContext, ToolOffer, tidy


class Scripted:
    """Replies from a script; each reply is a list of text chunks and tool calls."""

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


class ToolLoopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tools = ToolEngine()
        self.notes = NativeTools('notes', guidance='Write notes plainly.')
        self.calls = []

        @self.notes.tool('note', 'Write a note.', {'type': 'object', 'properties': {'text': {'type': 'string'}},
                                                   'required': ['text']})
        def note(text):
            self.calls.append(text)
            return f'noted {text}'

        self.tools.add_provider(self.notes)

    def model(self, replies):
        self.provider = Scripted(replies)
        engine = NeuralEngine({'test': ModelConnection('test', 'Test', 'controlled', self.provider)})
        return NeuralModel(engine, ModelChoice('test', 'small'))

    async def run_loop(self, model, messages, **options):
        return [event async for event in self.tools.converse(model, messages, **options)]

    async def test_runs_tools_until_the_model_replies(self):
        model = self.model([['Let me note that.', ToolCall('c1', 'note', {'text': 'jazz'})], ['Done', '.']])
        events = await self.run_loop(model, [Message('system', 'You are Roscoe.'), Message('user', 'I like jazz.')])
        self.assertEqual([event.kind for event in events],
                         ['delta', 'message', 'tool_call', 'tool_result', 'delta', 'delta', 'message', 'finished'])
        self.assertEqual(self.calls, ['jazz'])
        finished = events[-1].data
        self.assertEqual((finished['text'], finished['steps'], finished['stopped']), ('Done.', 2, False))
        self.assertEqual([message.role for message in finished['messages']], ['assistant', 'tool', 'assistant'])
        first, second = self.provider.seen
        self.assertIn('Write notes plainly.', first[0][0].content)
        self.assertEqual(first[1], ['note'])
        self.assertEqual(second[0][-1].tool_call_id, 'c1')

    async def test_only_offered_tools_can_run_and_supply_guidance(self):
        model = self.model([['No tools here.']])
        await self.run_loop(model, [Message('user', 'Hi')], offer=ToolOffer(exclude=frozenset({'note'})))
        self.assertEqual(self.provider.seen[0][1], [])
        self.assertEqual(self.provider.seen[0][0][0].role, 'user')

    async def test_a_name_from_two_providers_is_routed_by_provider(self):
        other = NativeTools('other')
        other.tool('note', 'Another note.')(lambda: 'other note')
        self.tools.add_provider(other)
        offered = self.tools.offer()
        self.assertEqual(sorted(spec.name for spec in offered.specs), ['notes__note', 'other__note'])
        model = self.model([[ToolCall('c1', 'other__note', {})], ['ok']])
        events = await self.run_loop(model, [Message('user', 'Hi')])
        result = next(event for event in events if event.kind == 'tool_result')
        self.assertEqual(result.data['content'], 'other note')

    async def test_the_step_limit_asks_before_continuing(self):
        replies = [[ToolCall(f'c{index}', 'note', {'text': str(index)})] for index in range(5)]
        asked = []

        async def decide(steps):
            asked.append(steps)
            return len(asked) == 1

        events = await self.run_loop(self.model(replies), [Message('user', 'Go')], max_steps=2, on_limit=decide)
        self.assertEqual(asked, [2, 4])
        self.assertTrue(events[-1].data['stopped'])
        self.assertEqual(self.calls, ['0', '1', '2', '3'])
        events = await self.run_loop(self.model([[ToolCall('c', 'note', {'text': 'x'})]]), [Message('user', 'Go')],
                                     max_steps=1)
        self.assertEqual([event.kind for event in events][-2:], ['limit', 'finished'])

    async def test_tools_receive_the_callers_context(self):
        seen = []

        class Contextual(NativeTools):
            async def invoke_with_context(self, name, arguments, context):
                seen.append(context)
                return 'ok'

        scoped = Contextual('scoped')
        scoped.tool('look', 'Look.')(lambda: 'unused')
        self.tools.add_provider(scoped)
        context = ToolInvocationContext(task_id='reply-1', conversation_id='chat:1', request_id='r1')
        await self.run_loop(self.model([[ToolCall('c1', 'look', {})], ['ok']]), [Message('user', 'Hi')],
                            context=context)
        self.assertEqual((seen[0].task_id, seen[0].conversation_id), ('reply-1', 'chat:1'))

    async def test_cancelling_the_loop_cancels_the_model_request(self):
        gate = asyncio.Event()

        class Slow(Scripted):
            async def generate(self, messages, *, model, tools, settings, stream):
                yield 'partial'
                await gate.wait()

        provider = Slow([])
        model = NeuralModel(NeuralEngine({'test': ModelConnection('test', 'Test', 'controlled', provider)}),
                            ModelChoice('test', 'small'))
        started = asyncio.Event()

        async def consume():
            async for event in self.tools.converse(model, [Message('user', 'Hi')]):
                started.set()

        runner = asyncio.create_task(consume())
        await started.wait()
        runner.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await runner

    async def test_an_unknown_connection_is_refused(self):
        model = NeuralModel(NeuralEngine({}), ModelChoice('missing', 'x'))
        with self.assertRaises(ProviderError) as raised:
            model.generate([Message('user', 'Hi')])
        self.assertEqual(raised.exception.code, 'unknown_connection')

    def test_tidy_drops_unanswered_calls_and_merges_user_turns(self):
        messages = tidy([Message('user', 'a'), Message('user', 'b'),
                         Message('assistant', '', tool_calls=(ToolCall('x', 'note'),)), Message('user', 'c')])
        self.assertEqual([(message.role, message.content) for message in messages], [('user', 'a\n\nb\n\nc')])


if __name__ == '__main__':
    unittest.main()
