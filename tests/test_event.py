"""Event engine: exact delivery, subscription lifecycle, and lag isolation."""

import asyncio
from pathlib import Path
import unittest

from miax.core import Core
from miax.event import EVENT_ENGINE, Event, EventEngine, EventError
from miax.event.module import EventEngineModule
import miax.event.engine as engine_module
import miax.event.module as module_file
from miax.identity import Identity

READING = 'sensor.reading/1'
READING_V2 = 'sensor.reading/2'
SENSOR = 'sensor/1'
SOURCE = Identity('sensor.module')


class EventEngineTests(unittest.TestCase):
    def engine(self, queue_size: int = 64) -> EventEngine:
        engine = EventEngine(queue_size=queue_size)
        self.addCleanup(engine.close)
        engine.register_type(READING, registrar=SOURCE)
        return engine

    def test_engine_imports_identity_only(self):
        source = Path(engine_module.__file__).read_text(encoding='utf-8')
        self.assertIn('miax.identity', source)
        self.assertNotIn('miax.core', source)
        self.assertNotIn('miax.neural', source)
        wrapper = Path(module_file.__file__).read_text(encoding='utf-8')
        self.assertIn('core.module', wrapper)
        self.assertNotIn('miax.neural', wrapper)

    def test_queue_size_must_be_positive(self):
        self.assertEqual(EventEngine().queue_size, 64)
        for invalid in (0, True, 1.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                EventEngine(queue_size=invalid)

    def test_register_accepts_the_same_definition_and_rejects_a_different_one(self):
        engine = self.engine()
        with self.assertRaises(EventError) as invalid:
            engine.register_type('NotAType', registrar=SOURCE)
        self.assertEqual(invalid.exception.code, 'invalid_type')
        with self.assertRaises(EventError) as named:
            engine.register_type(SENSOR, registrar='sensor.module')
        self.assertEqual(named.exception.code, 'invalid_event')
        self.assertEqual(engine.register_type(READING, registrar=SOURCE), engine.definition(READING))
        with self.assertRaises(EventError) as conflict:
            engine.register_type(READING, registrar=Identity('other'))
        self.assertEqual(conflict.exception.code, 'conflict')
        with self.assertRaises(EventError) as unknown:
            engine.definition(SENSOR)
        self.assertEqual(unknown.exception.code, 'unknown_type')

    def test_subscriptions_have_their_own_identity(self):
        engine = self.engine()
        with self.assertRaises(EventError) as unknown:
            engine.subscribe('sensor.alarm/1', subscriber=SOURCE)
        self.assertEqual(unknown.exception.code, 'unknown_type')
        first = engine.subscribe(READING, subscriber=SOURCE)
        second = engine.subscribe(READING, subscriber=SOURCE)
        self.assertNotEqual(first.identity, second.identity)
        self.assertEqual((first.subscriber, first.type_id, first.active), (SOURCE, READING, True))
        self.assertEqual(engine.subscriptions(READING), (first, second))
        self.assertIsNone(first.pull())

    def test_watchers_see_every_event_and_cannot_break_delivery(self):
        engine = self.engine()
        seen = []

        def broken(_event):
            raise RuntimeError('watcher bug')

        engine.watch(broken)
        stop = engine.watch(seen.append)
        subscription = engine.subscribe(READING, subscriber=SOURCE)
        with self.assertLogs('miax.event.engine', 'ERROR'):
            engine.publish(Event(READING, {'n': 1}, SOURCE))
        self.assertEqual([event.payload['n'] for event in seen], [1])
        self.assertEqual(subscription.pull().payload['n'], 1)
        stop()
        engine.publish(Event(READING, {'n': 2}, SOURCE))
        self.assertEqual(len(seen), 1)

    def test_exact_delivery_and_no_replay(self):
        engine = self.engine()
        engine.register_type(READING_V2, registrar=SOURCE)
        engine.register_type(SENSOR, registrar=SOURCE)
        engine.publish(Event(READING, {'n': 0}, SOURCE))
        reading_a = engine.subscribe(READING, subscriber=SOURCE)
        reading_b = engine.subscribe(READING, subscriber=SOURCE)
        version = engine.subscribe(READING_V2, subscriber=SOURCE)
        parent = engine.subscribe(SENSOR, subscriber=SOURCE)
        self.assertIsNone(reading_a.pull())
        payload = {'n': 1, 'nested': [True, None]}
        engine.publish(Event(READING, payload, SOURCE))
        payload['n'] = 9
        payload['nested'].append(False)
        expected = Event(READING, {'n': 1, 'nested': [True, None]}, SOURCE)
        first = reading_a.pull()
        self.assertEqual(first, expected)
        first.payload['n'] = 3
        self.assertEqual(reading_b.pull(), expected)
        self.assertIsNone(version.pull())
        self.assertIsNone(parent.pull())
        self.assertIsNone(reading_a.pull())

    def test_invalid_events_are_not_queued(self):
        engine = self.engine()
        subscription = engine.subscribe(READING, subscriber=SOURCE)
        refused = (
            (None, 'invalid_event'),
            (Event(READING, {'who': SOURCE}, SOURCE), 'invalid_event'),
            (Event(READING, {1: 'x'}, SOURCE), 'invalid_event'),
            (Event(READING, (1, 2), SOURCE), 'invalid_event'),
            (Event(READING, float('nan'), SOURCE), 'invalid_event'),
            (Event(READING, {'n': 1}, SOURCE, schema_version=2), 'invalid_event'),
            (Event(READING, {'n': 1}, 'sensor.module'), 'invalid_event'),
            (Event('sensor.alarm/1', {'n': 1}, SOURCE), 'unknown_type'),
        )
        for event, code in refused:
            with self.subTest(code=code, event=event):
                with self.assertRaises(EventError) as caught:
                    engine.publish(event)
                self.assertEqual(caught.exception.code, code)
        self.assertIsNone(subscription.pull())
        engine.publish(Event(READING, {'n': 2}, Identity.new()))
        self.assertEqual(subscription.pull().payload, {'n': 2})

    def test_cancel_is_independent_idempotent_and_releases_the_subscription(self):
        engine = self.engine()
        first = engine.subscribe(READING, subscriber=SOURCE)
        second = engine.subscribe(READING, subscriber=SOURCE)
        engine.publish(Event(READING, {'n': 1}, SOURCE))
        first.cancel()
        first.cancel()
        engine.publish(Event(READING, {'n': 2}, SOURCE))
        self.assertFalse(first.active)
        self.assertEqual(first.pull().payload, {'n': 1})
        self.assertIsNone(first.pull())
        self.assertEqual([second.pull().payload, second.pull().payload], [{'n': 1}, {'n': 2}])
        self.assertEqual(engine.subscriptions(), (second,))
        second.cancel()
        self.assertEqual((engine.subscriptions(), engine._by_type), ((), {}))

    def test_repeated_subscriptions_are_not_retained(self):
        engine = self.engine()
        for _ in range(100):
            subscription = engine.subscribe(READING, subscriber=SOURCE)
            engine.publish(Event(READING, {'n': 1}, SOURCE))
            subscription.cancel()
        self.assertEqual(engine._by_type, {})

    def test_a_full_queue_lags_only_that_subscription(self):
        engine = self.engine(queue_size=1)
        slow = engine.subscribe(READING, subscriber=SOURCE)
        fast = engine.subscribe(READING, subscriber=SOURCE)
        engine.publish(Event(READING, {'n': 1}, SOURCE))
        self.assertEqual(fast.pull().payload, {'n': 1})
        engine.publish(Event(READING, {'n': 2}, SOURCE))
        with self.assertRaises(EventError) as lagged:
            slow.pull()
        self.assertEqual(lagged.exception.code, 'lagged')
        self.assertIsNone(slow.pull())
        self.assertFalse(slow.active)
        self.assertEqual(engine.subscriptions(), (fast,))
        self.assertEqual(fast.pull().payload, {'n': 2})
        engine.publish(Event(READING, {'n': 3}, SOURCE))
        self.assertIsNone(slow.pull())
        self.assertEqual(fast.pull().payload, {'n': 3})

    def test_default_queue_accepts_64_then_lags(self):
        engine = self.engine()
        subscription = engine.subscribe(READING, subscriber=SOURCE)
        for number in range(65):
            engine.publish(Event(READING, {'n': number}, SOURCE))
        with self.assertRaises(EventError) as caught:
            subscription.pull()
        self.assertEqual(caught.exception.code, 'lagged')

    def test_close_refuses_new_work_and_ends_open_subscriptions(self):
        engine = EventEngine()
        engine.register_type(READING, registrar=SOURCE)
        subscription = engine.subscribe(READING, subscriber=SOURCE)
        engine.publish(Event(READING, {'n': 1}, SOURCE))
        engine.close()
        engine.close()
        self.assertFalse(subscription.active)
        self.assertEqual(engine.subscriptions(), ())
        self.assertEqual(subscription.pull().payload, {'n': 1})
        subscription.cancel()
        for action in (lambda: engine.publish(Event(READING, {'n': 2}, SOURCE)),
                       lambda: engine.subscribe(READING, subscriber=SOURCE),
                       lambda: engine.register_type(SENSOR, registrar=SOURCE)):
            with self.assertRaises(EventError) as caught:
                action()
            self.assertEqual(caught.exception.code, 'closed')


class EventEngineAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_receive_waits_for_publish_and_wakes_on_cancel_or_close(self):
        engine = EventEngine()
        self.addCleanup(engine.close)
        engine.register_type(READING, registrar=SOURCE)
        subscription = engine.subscribe(READING, subscriber=SOURCE)
        waiting = asyncio.create_task(subscription.receive())
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        engine.publish(Event(READING, {'n': 1}, SOURCE))
        self.assertEqual(await waiting, Event(READING, {'n': 1}, SOURCE))

        blocked = asyncio.create_task(subscription.receive())
        await asyncio.sleep(0)
        subscription.cancel()
        with self.assertRaises(EventError) as cancelled:
            await asyncio.wait_for(blocked, 1)
        self.assertEqual(cancelled.exception.code, 'cancelled')

        other = engine.subscribe(READING, subscriber=SOURCE)
        engine.publish(Event(READING, {'n': 2}, SOURCE))
        blocked = asyncio.create_task(other.receive())
        self.assertEqual((await blocked).payload, {'n': 2})
        blocked = asyncio.create_task(other.receive())
        await asyncio.sleep(0)
        engine.close()
        with self.assertRaises(EventError) as closed:
            await asyncio.wait_for(blocked, 1)
        self.assertEqual(closed.exception.code, 'closed')

    async def test_module_provides_the_engine_and_closes_it(self):
        core = Core()
        engine = EventEngine()
        core.modules.add(EventEngineModule(engine))
        await core.modules.start()
        self.assertEqual(core.modules.status()['modules']['miax.event']['state'], 'active')
        self.assertIs(core.registry.first(EVENT_ENGINE), engine)
        engine.register_type(READING, registrar=SOURCE)
        subscription = engine.subscribe(READING, subscriber=SOURCE)
        await core.modules.stop()
        self.assertFalse(subscription.active)
        with self.assertRaises(EventError) as caught:
            engine.publish(Event(READING, {'n': 2}, SOURCE))
        self.assertEqual(caught.exception.code, 'closed')
