import asyncio
from contextlib import aclosing
from dataclasses import replace
from decimal import Decimal
import unittest

from miax.neural.recovery import (
    RecoveryCompleted, RecoveryError, RecoveryFinished, RecoveryStarted, TextRecovery,
)
from miax.neural.text.messages import Message, ToolCall, ToolSpec
from miax.neural import (
    Capabilities, CatalogEntry, ModelCatalog, ModelReference, NeuralEngine,
    Offering, SettingCapability,
)
from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import Cost, ProviderReceipt


CAPABILITIES = Capabilities(
    {'text.generate': 'supported'}, {'temperature': SettingCapability('configurable')},
    {'streaming': 'supported', 'tools': 'supported'})


class Provider:
    def __init__(self, name, calls, *, failure=None, output=()):
        self.name, self.calls, self.failure, self.output = name, calls, failure, output
        self.closed = False

    async def discover(self):
        return ()

    async def capabilities(self, model):
        return CAPABILITIES

    async def generate(self, messages, **kwargs):
        self.calls.append((self.name, messages, kwargs))
        try:
            yield ProviderReceipt(model=self.name + '-actual', cost=Cost(Decimal('0.1'), 'test-unit'))
            for item in self.output:
                yield item
            if self.failure:
                raise ProviderError(self.failure, 'Safe failure.')
        finally:
            self.closed = True


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.catalog = ModelCatalog(':memory:')
        self.addCleanup(self.catalog.close)
        for entry in (CatalogEntry('f', 'family', 'Family'), CatalogEntry('m', 'model', 'Model', 'f'),
                      CatalogEntry('v', 'variant', 'Original', 'm', original=True),
                      CatalogEntry('q', 'variant', 'Quantized', 'm', original=False)):
            self.catalog.put(entry)
        self.providers = {}
        self.engine = NeuralEngine(catalog=self.catalog)
        self.addAsyncCleanup(self.engine.aclose)

    def provider(self, name, *, failure=None, output=(), variant='v'):
        provider = Provider(name, self.calls, failure=failure, output=output)
        self.providers[name] = provider
        self.engine.connections[name] = ModelConnection(name, name, 'test', provider)
        self.catalog.put_offering(Offering(name + '-o', variant, name, name + '-model', CAPABILITIES))
        return provider

    async def consume(self, recovery, reference, **kwargs):
        events = []
        async with aclosing(recovery.run(self.engine, reference, [Message('user', 'Hello')], **kwargs)) as stream:
            async for event in stream:
                events.append(event)
        return events

    async def test_caller_supplied_guard_runs_once_for_each_attempt(self):
        self.provider('a', failure='provider_timeout')
        self.provider('b', output=('Answer',))
        checks = []

        class Guard:
            def __init__(self, operation):
                self.operation = operation

            def initial_output(self):
                return self.operation.initial_output()

            def accumulate(self, output, delta):
                return self.operation.accumulate(output, delta)

            async def run(self):
                checks.append(self.operation.connection.id)
                async with aclosing(self.operation.run()) as events:
                    async for event in events:
                        yield event

        events = await self.consume(TextRecovery(max_attempts=2), ModelReference('m', ('a', 'b')),
                                    authorize=Guard)
        self.assertEqual(checks, ['a', 'b'])
        self.assertEqual(events[-1].output.content, 'Answer')

    async def test_opt_in_preserves_inputs_exact_identity_and_individual_attempt_receipts(self):
        self.provider('a', failure='provider_timeout')
        self.provider('b', output=('Answer',))
        reference = ModelReference('m', ('a', 'b'), {'local': True})
        for item in self.catalog.offerings():
            self.catalog.put_offering(replace(item, properties={'local': True}))
        events = await self.consume(TextRecovery(max_attempts=2), reference, settings={'temperature': 0.3})
        completed = events[-1]
        self.assertIsInstance(completed, RecoveryCompleted)
        self.assertEqual(completed.output.content, 'Answer')
        self.assertEqual([attempt.status for attempt in completed.attempts], ['failed', 'succeeded'])
        self.assertEqual([attempt.reference for attempt in completed.attempts], [reference, reference])
        self.assertEqual([attempt.receipt.inference.variant_id for attempt in completed.attempts], ['v', 'v'])
        self.assertEqual([attempt.receipt.inference.provider.model for attempt in completed.attempts],
                         ['a-actual', 'b-actual'])
        self.assertEqual([attempt.receipt.inference.provider.cost.amount for attempt in completed.attempts],
                         [Decimal('0.1'), Decimal('0.1')])
        self.assertEqual([call[0] for call in self.calls], ['a', 'b'])
        self.assertTrue(all(call[1] == (Message('user', 'Hello'),) for call in self.calls))
        self.assertTrue(all(call[2]['settings'] == {'temperature': 0.3} for call in self.calls))
        self.assertTrue(all(provider.closed for provider in self.providers.values()))
        self.assertEqual(sum(isinstance(event, RecoveryStarted) for event in events), 2)
        self.assertEqual(sum(isinstance(event, RecoveryFinished) for event in events), 2)

    async def test_partial_text_tool_calls_and_nontransient_errors_never_recover(self):
        for failure, output in (
            ('provider_unavailable', ('Partial',)),
            ('provider_timeout', (' ',)),
            ('provider_busy', (ToolCall('call', 'lookup'),)),
            ('provider_auth', ()),
            ('provider_limit', ()),
            ('invalid_response', ()),
        ):
            with self.subTest(failure=failure, output=output):
                self.calls.clear()
                self.provider('a', failure=failure, output=output)
                self.provider('b', output=('Must not run',))
                with self.assertRaises(RecoveryError) as caught:
                    await self.consume(TextRecovery(max_attempts=2), ModelReference('v', ('a', 'b')),
                                       tools=(ToolSpec('lookup', 'Look up data'),))
                self.assertEqual(caught.exception.code, failure)
                self.assertEqual(len(caught.exception.attempts), 1)
                self.assertEqual([call[0] for call in self.calls], ['a'])
                if output and isinstance(output[0], ToolCall):
                    self.assertEqual(caught.exception.attempts[0].output.tool_calls, output)
                else:
                    self.assertEqual(caught.exception.attempts[0].output.content, ''.join(output))

    async def test_attempt_limit_explicit_offering_and_provider_exhaustion_remain_terminal(self):
        self.provider('a', failure='provider_timeout')
        self.provider('b', output=('Must not run',))
        for limit, reference in (
            (1, ModelReference('v', ('a', 'b'))),
            (5, ModelReference('v', ('a',))),
            (5, ModelReference('a-o', ('a', 'b'))),
        ):
            with self.subTest(limit=limit, reference=reference):
                self.calls.clear()
                with self.assertRaises(RecoveryError):
                    await self.consume(TextRecovery(max_attempts=limit), reference)
                self.assertEqual([call[0] for call in self.calls], ['a'])
        with self.assertRaises(ValueError):
            TextRecovery(max_attempts=2).run(self.engine, ModelReference('v'), ())

    async def test_no_quantization_or_requirement_relaxation_and_no_identity_retargeting(self):
        self.provider('a', failure='provider_unavailable')
        self.provider('b', output=('Wrong variant',), variant='q')
        with self.assertRaises(RecoveryError) as caught:
            await self.consume(TextRecovery(max_attempts=2), ModelReference('m', ('a', 'b')))
        self.assertEqual([call[0] for call in self.calls], ['a'])
        self.assertEqual(caught.exception.attempts[0].error.code, 'provider_unavailable')

        self.calls.clear()
        self.provider('b', output=('Wrong policy',))
        self.catalog.put_offering(replace(self.catalog.offerings('a')[0], properties={'local': True}))
        with self.assertRaises(RecoveryError):
            await self.consume(TextRecovery(max_attempts=2), ModelReference('v', ('a', 'b'), {'local': True}))
        self.assertEqual([call[0] for call in self.calls], ['a'])

        self.calls.clear()
        catalog = self.catalog

        class ChangingProvider(Provider):
            async def generate(self, *args, **kwargs):
                async for event in super().generate(*args, **kwargs):
                    yield event
                catalog.put(replace(catalog.get('v'), identity='different-revision'))
                raise ProviderError('provider_unavailable', 'Interrupted.')

        self.engine.connections['a'] = ModelConnection('a', 'a', 'test', ChangingProvider('a', self.calls))
        with self.assertRaises(RecoveryError) as caught:
            await self.consume(TextRecovery(max_attempts=2), ModelReference('v', ('a', 'b')))
        self.assertEqual(caught.exception.code, 'identity_changed')
        self.assertEqual([call[0] for call in self.calls], ['a'])

    async def test_closing_recovery_cancels_the_owned_request_without_trying_another_provider(self):
        started, closed = asyncio.Event(), asyncio.Event()

        class WaitingProvider(Provider):
            async def generate(self, *args, **kwargs):
                started.set()
                try:
                    await asyncio.Event().wait()
                    yield 'Unreachable'
                finally:
                    closed.set()

        self.provider('a')
        self.engine.connections['a'] = ModelConnection('a', 'a', 'test', WaitingProvider('a', self.calls))
        self.provider('b', output=('Must not run',))
        stream = TextRecovery(max_attempts=2).run(self.engine, ModelReference('v', ('a', 'b')), ())
        event = await anext(stream)
        await started.wait()
        await stream.aclose()
        self.assertTrue(closed.is_set())
        self.assertEqual(event.request.snapshot.status, 'cancelled')
        self.assertEqual(self.calls, [])
