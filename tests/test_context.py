"""Context service: writer ownership, recall, superseding memory, windows and consolidation."""

import json
import unittest

from miax.context import (
    ConsolidationPolicy, Consolidator, ContextError, ContextService, InMemoryStore, NewEntry, RecordRef,
    WindowBudget, assemble, context_tools,
)


class FakeEmbedder:
    model = 'fake'
    vocabulary = ('coffee', 'tea', 'graphics', 'engine', 'trading')

    async def embed(self, texts):
        return [tuple(float(word in text.lower()) for word in self.vocabulary) + (0.01,) for text in texts]


class FailingEmbedder(FakeEmbedder):
    async def embed(self, texts):
        raise ContextError('provider_unavailable', 'down')


class FakeCompleter:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    async def complete(self, system, prompt):
        self.prompts.append(prompt)
        return self.reply


class ContextServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.service = ContextService(InMemoryStore(), device='test-device', embedder=FakeEmbedder())
        self.context = await self.service.create_context('continuous', 'Test assistant')

    async def test_single_writer_and_handover(self):
        await self.service.attach(self.context.id, 'agent-1')
        await self.service.attach(self.context.id, 'agent-2', 'reader')
        with self.assertRaises(ContextError) as caught:
            await self.service.attach(self.context.id, 'agent-2')
        self.assertEqual(caught.exception.code, 'writer_conflict')
        with self.assertRaises(ContextError):
            await self.service.append(self.context.id, [NewEntry('user', 'hi')], agent_id='agent-2')
        await self.service.hand_over(self.context.id, 'agent-1-v2')
        self.assertEqual(await self.service.writer(self.context.id), 'agent-1-v2')
        entries = await self.service.append(self.context.id, [NewEntry('user', 'a'), NewEntry('assistant', 'b')],
                                            agent_id='agent-1-v2')
        self.assertEqual([item.seq for item in entries], [2, 3])
        self.assertEqual(entries[0].device, 'test-device')

    async def test_superseded_memory_leaves_recall(self):
        old = await self.service.remember('George prefers tea in the morning')
        new = await self.service.remember('George prefers coffee in the morning', supersedes=old.id)
        await self.service.embed_pending()
        result = await self.service.recall('what does George drink in the morning', kinds=('memory',))
        self.assertEqual([hit.ref.id for hit in result.hits], [new.id])
        self.assertEqual((await self.service.store.get_memories([old.id]))[0].status, 'superseded')
        self.assertIn('semantic', result.strategies)

    async def test_recall_survives_failing_strategy(self):
        service = ContextService(InMemoryStore(), embedder=FailingEmbedder())
        await service.remember('The graphics engine uses Vulkan')
        result = await service.recall('graphics engine')
        self.assertEqual(result.strategies['semantic'], 'provider_unavailable')
        self.assertEqual(result.hits[0].content, 'The graphics engine uses Vulkan')

    async def test_entity_and_topic_recall(self):
        memory = await self.service.remember('Uses a 4090 for rendering')
        await self.service.note_entity('Helios', kind='project', refs=[RecordRef('memory', memory.id)])
        result = await self.service.recall('status of Helios', kinds=('memory',))
        self.assertEqual(result.hits[0].ref.id, memory.id)
        self.assertIn('entity', result.hits[0].strategies)

    async def test_window_prefers_summary_and_recent_entries(self):
        await self.service.append(self.context.id, [NewEntry('user', 'old ' * 400) for _ in range(5)])
        await self.service.summarize(self.context.id, 'Earlier: talked about old things.', first=1, last=5)
        await self.service.append(self.context.id, [
            NewEntry('assistant', 'calling', data={'tool_calls': [{'id': 't', 'name': 'x', 'arguments': {}}]}),
            NewEntry('tool', 'result', data={'tool_call_id': 't'}), NewEntry('user', 'latest question')])
        window = await assemble(self.service, self.context.id, budget=WindowBudget(tokens=2000), query='question')
        self.assertEqual(window.summary.content, 'Earlier: talked about old things.')
        self.assertEqual([item.content for item in window.entries], ['calling', 'result', 'latest question'])
        tight = await assemble(self.service, self.context.id, budget=WindowBudget(tokens=30))
        self.assertNotEqual(tight.entries[0].role, 'tool')

    async def test_consolidation_extracts_supersedes_and_compacts(self):
        old = await self.service.remember('Trading budget is 100 USD')
        reply = json.dumps({'memories': [{'content': 'Trading budget is 500 USD', 'kind': 'decision',
                                          'supersedes': old.id, 'topics': ['Trading'], 'entities': ['Kraken']}],
                            'topics': [{'title': 'Trading', 'description': 'Crypto trading work'}],
                            'entry_topics': ['Trading']})
        completer = FakeCompleter(reply)
        consolidator = Consolidator(self.service, completer, policy=ConsolidationPolicy(
            min_entries=2, compact_after_tokens=50, keep_recent_tokens=10))
        await self.service.append(self.context.id, [NewEntry('user', 'raise the trading budget to 500 ' * 20),
                                                    NewEntry('assistant', 'Done, budget is now 500.')])
        await consolidator.run_once()
        active = await self.service.memories()
        self.assertEqual([item.content for item in active], ['Trading budget is 500 USD'])
        topic = await self.service.find_topic('trading')
        view = await self.service.open_topic(topic.id)
        self.assertEqual(len(view.memories), 1)
        self.assertTrue(view.entries)
        history = await self.service.history(self.context.id)
        self.assertEqual(history[-1].role, 'summary')
        self.assertEqual(len([item for item in history if item.role != 'summary']), 2)
        await consolidator.run_once()
        self.assertEqual(len(completer.prompts), 2)  # one extraction, one compaction; nothing new afterwards

    async def test_tools_use_caller_scope(self):
        tools = context_tools(self.service)
        scope = {'context_id': self.context.id, 'agent_id': 'agent-1'}
        other = await self.service.create_context('task', 'Private project')
        await self.service.append(other.id, [NewEntry('user', 'Private engine detail')])
        stored = json.loads((await tools.invoke('remember', {'content': 'Likes jazz', 'topic': 'Music'}, scope)).content)
        opened = json.loads((await tools.invoke('open_topic', {'topic': 'music'}, scope)).content)
        self.assertEqual(opened['memories'], ['Likes jazz'])
        self.assertEqual(opened['history'], [])
        memory = (await self.service.store.get_memories([stored['id']]))[0]
        self.assertEqual(memory.sources, (RecordRef('context', self.context.id),))
        recalled = json.loads((await tools.invoke('recall', {'query': 'Private engine detail'}, scope)).content)
        self.assertFalse(any('Private engine detail' in item['content'] for item in recalled))
        missing = await tools.invoke('open_topic', {'topic': 'nothing'}, scope)
        self.assertTrue(missing.is_error)


if __name__ == '__main__':
    unittest.main()
