import asyncio
import unittest

from miax.core import ContractRegistry, CoreError, ModuleManager
from miax.event import EVENT_ENGINE, EventEngine
from miax.event.module import EventEngineModule
from miax.identity import Identity
from miax.tasks import TASK_ENGINE, TASK_EVENT, TaskEngine, TaskEngineModule, TaskError


class TaskEngineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = TaskEngine()
        self.addAsyncCleanup(self.engine.close)

    async def test_a_lane_runs_in_order_and_lanes_run_concurrently(self):
        order, gate = [], asyncio.Event()

        def work(name, wait=None):
            async def run(_control):
                order.append(f'start {name}')
                if wait is not None:
                    await wait.wait()
                order.append(f'end {name}')
                return name
            return run

        first = self.engine.start('reply', 'first', work('a1', gate), lane='a')
        second = self.engine.start('reply', 'second', work('a2'), lane='a')
        other = self.engine.start('reply', 'other', work('b1'), lane='b')
        self.assertEqual(await self.engine.wait(other.id), 'b1')
        self.assertEqual(self.engine.info(second.id).status, 'queued')
        gate.set()
        self.assertEqual(await self.engine.wait(second.id), 'a2')
        self.assertEqual(await self.engine.wait(first.id), 'a1')
        self.assertLess(order.index('end a1'), order.index('start a2'))
        self.assertLess(order.index('end b1'), order.index('end a1'))

    async def test_stop_ends_running_and_queued_work_and_its_children(self):
        started = asyncio.Event()

        async def forever(_control):
            started.set()
            await asyncio.Event().wait()

        parent = self.engine.start('agent', 'parent', forever, lane='x')
        queued = self.engine.start('reply', 'queued', forever, lane='x')
        await started.wait()
        child = self.engine.start('agent', 'child', forever, parent_id=parent.id)
        await self.engine.stop(parent.id, reason='user')
        for task in (parent, child):
            self.assertEqual(self.engine.info(task.id).status, 'stopped')
            with self.assertRaises(TaskError) as raised:
                await self.engine.wait(task.id)
            self.assertEqual(raised.exception.code, 'stopped')
        self.assertEqual(self.engine.info(parent.id).error, 'user')
        await self.engine.stop(queued.id)
        self.assertEqual(self.engine.info(queued.id).status, 'stopped')
        self.assertEqual(self.engine.tasks(), ())

    async def test_stopping_queued_work_keeps_the_lane_order(self):
        gate, order = asyncio.Event(), []

        async def first(_control):
            await gate.wait()
            order.append('first')

        async def last(_control):
            order.append('last')

        running = self.engine.start('reply', 'first', first, lane='a')
        queued = self.engine.start('reply', 'middle', last, lane='a')
        final = self.engine.start('reply', 'last', last, lane='a')
        await self.engine.stop(queued.id)
        await asyncio.sleep(0.01)
        self.assertEqual(order, [])
        gate.set()
        await self.engine.wait(final.id)
        await self.engine.wait(running.id)
        self.assertEqual(order, ['first', 'last'])

    async def test_failure_is_kept_with_its_code(self):
        class Refused(Exception):
            code = 'refused'

        async def fail(_control):
            raise Refused('no')

        task = self.engine.start('job', 'fails', fail)
        with self.assertRaises(TaskError) as raised:
            await self.engine.wait(task.id)
        self.assertEqual(raised.exception.code, 'failed')
        self.assertEqual(self.engine.info(task.id).error, 'refused')

    async def test_messages_reach_running_work_and_pause_waits_for_a_decision(self):
        async def work(control):
            first = await control.receive()
            proceed = await control.pause('max_steps', {'steps': 3})
            return first, proceed, control.pending()

        task = self.engine.start('agent', 'steerable', work)
        self.engine.send(task.id, 'focus on tests')
        while self.engine.info(task.id).status != 'paused':
            await asyncio.sleep(0)
        self.assertEqual(self.engine.info(task.id).paused_for, 'max_steps')
        self.engine.send(task.id, 'later')
        self.assertTrue(self.engine.resume(task.id, True))
        self.assertFalse(self.engine.resume(task.id, True))
        self.assertEqual(await self.engine.wait(task.id), ('focus on tests', True, ['later']))
        with self.assertRaises(TaskError) as raised:
            self.engine.send(task.id, 'too late')
        self.assertEqual(raised.exception.code, 'task_finished')

    async def test_stopping_a_paused_task_answers_no(self):
        answers = []

        async def work(control):
            answers.append(await control.pause('approval'))
            await asyncio.Event().wait()

        task = self.engine.start('agent', 'paused', work)
        while self.engine.info(task.id).status != 'paused':
            await asyncio.sleep(0)
        await self.engine.stop(task.id)
        self.assertEqual(answers, [False])

    async def test_listeners_receive_reports_and_the_tree_shows_parentage(self):
        events = []
        self.engine.subscribe(events.append)
        gate = asyncio.Event()

        async def parent_work(control):
            control.report('delta', text='hello')
            control.update(status_line='working')
            await gate.wait()

        parent = self.engine.start('agent', 'parent', parent_work)
        child = self.engine.start('agent', 'child', lambda _control: gate.wait(), parent_id=parent.id)
        await asyncio.sleep(0)
        (node,) = self.engine.tree()
        self.assertEqual((node.info.id, node.children[0].info.id), (parent.id, child.id))
        self.assertEqual(self.engine.info(parent.id).metadata['status_line'], 'working')
        gate.set()
        await self.engine.wait(parent.id)
        self.assertIn(('delta', {'text': 'hello'}), [(event.kind, dict(event.data)) for event in events])
        with self.assertRaises(TaskError):
            self.engine.start('agent', 'late', parent_work, parent_id=parent.id)

    async def test_active_child_stays_visible_when_its_parent_finishes(self):
        release = asyncio.Event()
        parent = self.engine.start('reply', 'parent', lambda control: asyncio.sleep(0))
        child = self.engine.start('agent', 'child', lambda control: release.wait(), parent_id=parent.id)
        await self.engine.wait(parent.id)
        self.assertEqual([node.info.id for node in self.engine.tree()], [child.id])
        roots = self.engine.tree(include_finished=True)
        self.assertEqual((roots[0].info.id, roots[0].children[0].info.id), (parent.id, child.id))
        release.set()
        await self.engine.wait(child.id)

    async def test_active_descendant_of_finished_chain_is_a_root(self):
        release = asyncio.Event()
        parent = self.engine.start('reply', 'parent', lambda control: asyncio.sleep(0))
        child = self.engine.start('agent', 'child', lambda control: asyncio.sleep(0), parent_id=parent.id)
        grandchild = self.engine.start('job', 'grandchild', lambda control: release.wait(), parent_id=child.id)
        await self.engine.wait(parent.id)
        await self.engine.wait(child.id)
        self.assertEqual([node.info.id for node in self.engine.tree()], [grandchild.id])
        tree = self.engine.tree(include_finished=True)
        self.assertEqual(tree[0].children[0].children[0].info.id, grandchild.id)
        release.set()
        await self.engine.wait(grandchild.id)

    async def test_notices_go_to_the_event_engine_without_reported_content(self):
        events = EventEngine()
        engine = TaskEngine(events=events)
        self.addAsyncCleanup(engine.close)
        subscription = events.subscribe(TASK_EVENT, subscriber=Identity('test'))

        async def work(control):
            control.report('delta', text='private')
            return 'done'

        task = engine.start('reply', 'secret title', work, lane='chat:1', owner='roscoe')
        await engine.wait(task.id)
        kinds = []
        while (event := subscription.pull()) is not None:
            kinds.append(event.payload['kind'])
            self.assertNotIn('private', str(event.payload))
            self.assertNotIn('secret', str(event.payload))
        self.assertEqual(kinds, ['queued', 'started', 'finished'])

    async def test_schedules_start_repeated_runs_until_cancelled(self):
        runs = []

        def build():
            async def run(_control):
                runs.append(1)
            return run

        item = self.engine.schedule('reminder', 'check', build, delay=0, every=0.01, owner='memory')
        while len(runs) < 2:
            await asyncio.sleep(0.005)
        self.assertEqual(self.engine.schedules(owner='memory')[0].id, item.id)
        self.assertTrue(self.engine.cancel_schedule(item.id))
        self.assertEqual(self.engine.schedules(), ())
        with self.assertRaises(TaskError):
            self.engine.schedule('reminder', 'bad', build, every=0)

    async def test_finished_tasks_are_kept_up_to_the_history_limit(self):
        engine = TaskEngine(history=1)
        self.addAsyncCleanup(engine.close)

        async def done(_control):
            return None

        first = engine.start('job', 'one', done)
        await engine.wait(first.id)
        second = engine.start('job', 'two', done)
        await engine.wait(second.id)
        await asyncio.sleep(0)
        third = engine.start('job', 'three', done)
        await engine.wait(third.id)
        ids = [info.id for info in engine.tasks(include_finished=True)]
        self.assertNotIn(first.id, ids)
        self.assertIn(third.id, ids)

    async def test_the_module_provides_the_engine_and_publishes_notices(self):
        registry = ContractRegistry()
        manager = ModuleManager(registry)
        events = EventEngineModule()
        tasks = TaskEngineModule()
        manager.add(events)
        manager.add(tasks)
        await manager.start()
        self.assertIs(registry.first(TASK_ENGINE), tasks.engine)
        self.assertIs(tasks.engine.events, events.engine)
        self.assertIs(registry.first(EVENT_ENGINE), events.engine)
        with self.assertRaises(CoreError) as busy:
            await manager.replace_module('miax.tasks', TaskEngineModule())
        self.assertEqual(busy.exception.code, 'module_busy')
        await manager.stop()
        self.assertIsNone(tasks.engine.events)


if __name__ == '__main__':
    unittest.main()
