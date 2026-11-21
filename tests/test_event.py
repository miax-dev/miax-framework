"""Event engine: exact delivery, subscription identity, and lag isolation."""

import asyncio
from pathlib import Path
import unittest

from miax.core import MODULE_TYPE, Core
from miax.event import EVENT_ENGINE, SUBSCRIPTION_TYPE, Event, EventEngine, EventError
from miax.event.module import EventEngineModule
import miax.event.engine as engine_module
import miax.event.module as module_file
from miax.identity import IdentityRegistry

READING = 'sensor.reading/1'
READING_V2 = 'sensor.reading/2'
SENSOR = 'sensor/1'


def module_authority(identities: IdentityRegistry):
    identities.register_type(MODULE_TYPE, authority=identities.root, can_issue=True, durable=False)
    return identities.issue(MODULE_TYPE, issuer=identities.root)


class EventEngineTests(unittest.TestCase):
    def engine(self, identities: IdentityRegistry | None = None, queue_size: int = 64) -> EventEngine:
        engine = EventEngine(identities, queue_size=queue_size)
        self.addCleanup(engine.close)
        return engine

    def test_engine_imports_identity_only(self):
        source = Path(engine_module.__file__).read_text(encoding='utf-8')
        self.assertIn('miax.identity', source)
        self.assertNotIn('miax.core', source)
        self.assertNotIn('miax.neural', source)
        wrapper = Path(module_file.__file__).read_text(encoding='utf-8')
        self.assertIn('core.module', wrapper)
        self.assertNotIn('miax.neural', wrapper)

    def test_direct_use_keeps_the_given_registry(self):
        identities = IdentityRegistry()
        engine = self.engine(identities)
        self.assertIs(engine.identities, identities)
        self.assertEqual(engine.queue_size, 64)
        definition = identities.definition(SUBSCRIPTION_TYPE)
        self.assertEqual(definition.registrar, identities.root)
        self.assertFalse(definition.can_issue)
        self.assertFalse(definition.durable)
        with self.assertRaises(ValueError):
            EventEngine(queue_size=0)
        with self.assertRaises(ValueError):
            EventEngine(queue_size=True)

    def test_register_accepts_the_same_definition_and_rejects_a_different_one(self):
        identities = IdentityRegistry()
        authority = module_authority(identities)
        other = module_authority(identities)
        engine = self.engine(identities)
        with self.assertRaises(EventError) as invalid:
            engine.register_type('NotAType', authority=authority)
        self.assertEqual(invalid.exception.code, 'invalid_type')
        subject_type = identities.register_type('miax.example.subject/1', authority=identities.root,
                                                 can_issue=False, durable=False)
        subject = identities.issue(subject_type.type_id, issuer=identities.root)
        with self.assertRaises(EventError) as refused:
            engine.register_type(READING, authority=subject)
        self.assertEqual(refused.exception.code, 'not_an_authority')
        with self.assertRaises(EventError) as missing:
            engine.register_type(READING, authority=IdentityRegistry().root)
        self.assertEqual(missing.exception.code, 'unknown_identity')
        identities.retire(other, issuer=identities.root)
        with self.assertRaises(EventError) as retired:
            engine.register_type(READING, authority=other)
        self.assertEqual(retired.exception.code, 'retired')

        registered = engine.register_type(READING, authority=authority)
        again = engine.register_type(READING, authority=authority)
        self.assertEqual(again, registered)
        self.assertEqual(engine.definition(READING).registrar, authority)
        with self.assertRaises(EventError) as conflict:
            engine.register_type(READING, authority=identities.root)
        self.assertEqual(conflict.exception.code, 'conflict')
        self.assertEqual(engine.definition(READING).registrar, authority)

    def test_subscribe_mints_a_subscription_for_an_active_authority(self):
        identities = IdentityRegistry()
        subscriber = module_authority(identities)
        engine = self.engine(identities)
        engine.register_type(READING, authority=subscriber)
        identities.register_type('miax.example.subject/1', authority=identities.root, can_issue=False, durable=False)
        subject = identities.issue('miax.example.subject/1', issuer=identities.root)
        with self.assertRaises(EventError) as unknown:
            engine.subscribe('sensor.alarm/1', subscriber=subscriber)
        self.assertEqual(unknown.exception.code, 'unknown_type')
        with self.assertRaises(EventError) as refused:
            engine.subscribe(READING, subscriber=subject)
        self.assertEqual(refused.exception.code, 'not_an_authority')

        subscription = engine.subscribe(READING, subscriber=subscriber)
        record = identities.resolve(subscription.identity)
        self.assertEqual((record.type_id, record.issuer, record.state), (SUBSCRIPTION_TYPE, subscriber, 'active'))
        self.assertNotEqual(subscription.identity, subscriber)
        self.assertFalse(identities.definition(SUBSCRIPTION_TYPE).can_issue)
        self.assertFalse(identities.definition(SUBSCRIPTION_TYPE).durable)
        self.assertEqual(identities.issued_by(subscriber, type_id=SUBSCRIPTION_TYPE), (record,))
        with self.assertRaises(EventError) as nested:
            engine.subscribe(READING, subscriber=subscription.identity)
        self.assertEqual(nested.exception.code, 'not_an_authority')
        self.assertIsNone(subscription.pull())

    def test_exact_delivery_and_no_replay(self):
        identities = IdentityRegistry()
        origin = module_authority(identities)
        engine = self.engine(identities)
        for type_id in (READING, READING_V2, SENSOR):
            engine.register_type(type_id, authority=origin)
        engine.publish(Event(READING, {'n': 0}, origin))
        reading_a = engine.subscribe(READING, subscriber=origin)
        reading_b = engine.subscribe(READING, subscriber=origin)
        version = engine.subscribe(READING_V2, subscriber=origin)
        parent = engine.subscribe(SENSOR, subscriber=origin)
        self.assertIsNone(reading_a.pull())
        payload = {'n': 1, 'nested': [True, None]}
        engine.publish(Event(READING, payload, origin))
        payload['n'] = 9
        payload['nested'].append(False)
        expected = Event(READING, {'n': 1, 'nested': [True, None]}, origin)
        first = reading_a.pull()
        self.assertEqual(first, expected)
        first.payload['n'] = 3
        self.assertEqual(reading_b.pull(), expected)
        self.assertIsNone(version.pull())
        self.assertIsNone(parent.pull())
        self.assertIsNone(reading_a.pull())

    def test_invalid_events_are_not_queued(self):
        identities = IdentityRegistry()
        origin = module_authority(identities)
        identities.register_type('miax.example.subject/1', authority=identities.root, can_issue=False, durable=False)
        subject = identities.issue('miax.example.subject/1', issuer=identities.root)
        engine = self.engine(identities)
        engine.register_type(READING, authority=origin)
        subscription = engine.subscribe(READING, subscriber=origin)
        engine.publish(Event(READING, {'n': 1}, subject))
        self.assertEqual(subscription.pull().origin, subject)
        identities.retire(subject, issuer=identities.root)
        refused = (
            (None, 'invalid_event'),
            (Event(READING, {'who': origin}, origin), 'invalid_event'),
            (Event(READING, {1: 'x'}, origin), 'invalid_event'),
            (Event(READING, (1, 2), origin), 'invalid_event'),
            (Event(READING, float('nan'), origin), 'invalid_event'),
            (Event(READING, {'n': 1}, origin, schema_version=2), 'invalid_event'),
            (Event('sensor.alarm/1', {'n': 1}, origin), 'unknown_type'),
            (Event(READING, {'n': 1}, subject), 'retired'),
            (Event(READING, {'n': 1}, IdentityRegistry().root), 'unknown_identity'),
        )
        for event, code in refused:
            with self.subTest(code=code, event=event):
                with self.assertRaises(EventError) as caught:
                    engine.publish(event)
                self.assertEqual(caught.exception.code, code)
        self.assertIsNone(subscription.pull())
        engine.publish(Event(READING, {'n': 2}, origin))
        self.assertEqual(subscription.pull(), Event(READING, {'n': 2}, origin))

    def test_two_subscriptions_cancel_independently(self):
        identities = IdentityRegistry()
        subscriber = module_authority(identities)
        engine = self.engine(identities)
        engine.register_type(READING, authority=subscriber)
        first = engine.subscribe(READING, subscriber=subscriber)
        second = engine.subscribe(READING, subscriber=subscriber)
        engine.publish(Event(READING, {'n': 1}, subscriber))
        first.cancel()
        engine.publish(Event(READING, {'n': 2}, subscriber))
        self.assertEqual(first.pull().payload, {'n': 1})
        self.assertIsNone(first.pull())
        self.assertEqual(second.pull().payload, {'n': 1})
        self.assertEqual(second.pull().payload, {'n': 2})
        self.assertEqual(identities.resolve(first.identity).state, 'retired')
        self.assertEqual(identities.resolve(second.identity).state, 'active')
        self.assertEqual(identities.resolve(subscriber).state, 'active')
        with self.assertRaises(EventError) as caught:
            first.cancel()
        self.assertEqual(caught.exception.code, 'retired')

    def test_retiring_the_subscriber_cascades_to_every_subscription(self):
        identities = IdentityRegistry()
        subscriber = module_authority(identities)
        engine = self.engine(identities)
        engine.register_type(READING, authority=subscriber)
        first = engine.subscribe(READING, subscriber=subscriber)
        second = engine.subscribe(READING, subscriber=subscriber)
        engine.publish(Event(READING, {'n': 1}, subscriber))
        identities.retire(subscriber, issuer=identities.root)
        self.assertEqual(identities.resolve(subscriber).state, 'retired')
        self.assertEqual(identities.resolve(first.identity).state, 'retired')
        self.assertEqual(identities.resolve(second.identity).state, 'retired')
        engine.publish(Event(READING, {'n': 2}, identities.root))
        self.assertEqual(first.pull().payload, {'n': 1})
        self.assertIsNone(first.pull())
        self.assertEqual(second.pull().payload, {'n': 1})
        self.assertIsNone(second.pull())
        with self.assertRaises(EventError) as caught:
            engine.subscribe(READING, subscriber=subscriber)
        self.assertEqual(caught.exception.code, 'retired')

    def test_a_full_queue_lags_only_that_subscription(self):
        identities = IdentityRegistry()
        subscriber = module_authority(identities)
        engine = self.engine(identities, queue_size=1)
        engine.register_type(READING, authority=subscriber)
        slow = engine.subscribe(READING, subscriber=subscriber)
        fast = engine.subscribe(READING, subscriber=subscriber)
        engine.publish(Event(READING, {'n': 1}, subscriber))
        self.assertEqual(fast.pull().payload, {'n': 1})
        engine.publish(Event(READING, {'n': 2}, subscriber))
        with self.assertRaises(EventError) as lagged:
            slow.pull()
        self.assertEqual(lagged.exception.code, 'lagged')
        self.assertIsNone(slow.pull())
        self.assertEqual(fast.pull().payload, {'n': 2})
        self.assertEqual(identities.resolve(slow.identity).state, 'retired')
        self.assertEqual(identities.resolve(fast.identity).state, 'active')
        self.assertEqual(identities.resolve(subscriber).state, 'active')
        engine.publish(Event(READING, {'n': 3}, subscriber))
        self.assertIsNone(slow.pull())
        self.assertEqual(fast.pull().payload, {'n': 3})

    def test_default_queue_accepts_64_then_lags(self):
        identities = IdentityRegistry()
        engine = self.engine(identities)
        engine.register_type(READING, authority=identities.root)
        subscription = engine.subscribe(READING, subscriber=identities.root)
        for number in range(64):
            engine.publish(Event(READING, {'n': number}, identities.root))
        engine.publish(Event(READING, {'n': 64}, identities.root))
        with self.assertRaises(EventError) as caught:
            subscription.pull()
        self.assertEqual(caught.exception.code, 'lagged')
        self.assertEqual(identities.resolve(subscription.identity).state, 'retired')

    def test_bind_keeps_the_first_subscription_registrar(self):
        identities = IdentityRegistry()
        registrar = module_authority(identities)
        identities.register_type(SUBSCRIPTION_TYPE, authority=registrar, can_issue=False, durable=False)
        engine = self.engine()
        engine.bind(identities)
        self.assertIs(engine.identities, identities)
        self.assertEqual(identities.definition(SUBSCRIPTION_TYPE).registrar, registrar)
        engine.register_type(READING, authority=registrar)
        subscription = engine.subscribe(READING, subscriber=registrar)
        self.assertEqual(identities.resolve(subscription.identity).issuer, registrar)

    def test_bind_rejects_a_subscription_type_that_can_issue_or_is_durable(self):
        for can_issue, durable in ((True, False), (False, True), (True, True)):
            identities = IdentityRegistry()
            identities.register_type(SUBSCRIPTION_TYPE, authority=identities.root, can_issue=can_issue, durable=durable)
            engine = self.engine()
            previous = engine.identities
            with self.subTest(can_issue=can_issue, durable=durable):
                with self.assertRaises(EventError) as caught:
                    engine.bind(identities)
                self.assertEqual(caught.exception.code, 'conflict')
                self.assertIs(engine.identities, previous)

    def test_bind_waits_until_no_subscription_is_open(self):
        identities = IdentityRegistry()
        engine = self.engine(identities)
        engine.register_type(READING, authority=identities.root)
        subscription = engine.subscribe(READING, subscriber=identities.root)
        engine.bind(identities)
        other = IdentityRegistry()
        with self.assertRaises(EventError) as caught:
            engine.bind(other)
        self.assertEqual(caught.exception.code, 'conflict')
        self.assertIs(engine.identities, identities)
        engine.publish(Event(READING, {'n': 1}, identities.root))
        self.assertEqual(subscription.pull().payload, {'n': 1})
        subscription.cancel()
        engine.bind(other)
        self.assertIs(engine.identities, other)

    def test_close_refuses_new_events_and_retires_open_subscriptions(self):
        identities = IdentityRegistry()
        engine = EventEngine(identities)
        engine.register_type(READING, authority=identities.root)
        subscription = engine.subscribe(READING, subscriber=identities.root)
        engine.publish(Event(READING, {'n': 1}, identities.root))
        engine.close()
        engine.close()
        self.assertEqual(subscription.pull().payload, {'n': 1})
        self.assertEqual(identities.resolve(subscription.identity).state, 'retired')
        with self.assertRaises(EventError) as caught:
            engine.publish(Event(READING, {'n': 2}, identities.root))
        self.assertEqual(caught.exception.code, 'closed')
        with self.assertRaises(EventError) as cancelled:
            subscription.cancel()
        self.assertEqual(cancelled.exception.code, 'closed')


class EventEngineAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_receive_waits_until_publish_and_cancel_unblocks(self):
        identities = IdentityRegistry()
        engine = EventEngine(identities)
        self.addCleanup(engine.close)
        engine.register_type(READING, authority=identities.root)
        subscription = engine.subscribe(READING, subscriber=identities.root)
        waiting = asyncio.create_task(subscription.receive())
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        engine.publish(Event(READING, {'n': 1}, identities.root))
        self.assertEqual(await waiting, Event(READING, {'n': 1}, identities.root))

        blocked = asyncio.create_task(subscription.receive())
        await asyncio.sleep(0)
        subscription.cancel()
        with self.assertRaises(EventError) as caught:
            await blocked
        self.assertEqual(caught.exception.code, 'retired')

    async def test_module_binds_the_core_registry(self):
        core = Core()
        engine = EventEngine()
        self.addAsyncCleanup(core.modules.stop)
        self.addCleanup(engine.close)
        self.assertIsNot(engine.identities, core.identities)
        core.modules.add(EventEngineModule(engine))
        await core.modules.start()
        self.assertEqual(core.modules.status()['modules']['miax.event']['state'], 'active')
        self.assertIs(engine.identities, core.identities)
        self.assertIs(core.registry.first(EVENT_ENGINE), engine)
        authority = core.modules.module('miax.event').identity
        engine.register_type(READING, authority=authority)
        subscription = engine.subscribe(READING, subscriber=authority)
        record = core.identities.resolve(subscription.identity)
        self.assertEqual((record.type_id, record.issuer, record.state), (SUBSCRIPTION_TYPE, authority, 'active'))
        definition = core.identities.definition(SUBSCRIPTION_TYPE)
        self.assertFalse(definition.can_issue)
        self.assertFalse(definition.durable)
        engine.publish(Event(READING, {'n': 1}, authority))
        self.assertEqual(subscription.pull(), Event(READING, {'n': 1}, authority))
        await core.modules.stop()
        with self.assertRaises(EventError) as caught:
            engine.publish(Event(READING, {'n': 2}, authority))
        self.assertEqual(caught.exception.code, 'closed')
        self.assertEqual(core.identities.resolve(subscription.identity).state, 'retired')
