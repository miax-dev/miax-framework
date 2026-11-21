"""Controlled request lifecycle tests; no model servers or paid inference."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
import unittest

from miax.core import MODULE_TYPE, Core
from miax.identity import Identity, IdentityRegistry
from miax.neural.text.messages import Message, ToolCall, ToolSpec
from miax.neural import (
    REQUEST_TYPE, Capabilities, InferenceCancelled, InferenceDelta, InferenceSnapshot, NeuralEngine,
    ObserverLagged, TextGeneration,
)
from miax.neural.module import NeuralEngineModule
from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError


class CountingOperation:
    """A non-text operation whose producer and cleanup can be advanced explicitly."""

    def __init__(self):
        self.started = asyncio.Event()
        self.closed = asyncio.Event()
        self.cleanup_started = asyncio.Event()
        self.cleanup_gate = asyncio.Event()
        self.cleanup_gate.set()
        self.inputs: asyncio.Queue[int | Exception | None] = asyncio.Queue()
        self.advanced: asyncio.Queue[None] = asyncio.Queue()
        self.runs = 0

    def initial_output(self) -> int:
        return 0

    def accumulate(self, output: int, delta: int) -> int:
        return output + delta

    async def run(self) -> AsyncGenerator[int, None]:
        self.runs += 1
        self.started.set()
        try:
            while True:
                item = await self.inputs.get()
                if item is None:
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
                self.advanced.put_nowait(None)
        finally:
            self.cleanup_started.set()
            await self.cleanup_gate.wait()
            self.closed.set()

    async def push(self, value: int):
        self.inputs.put_nowait(value)
        await self.advanced.get()

    def finish(self):
        self.inputs.put_nowait(None)


class RequestTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.identities = IdentityRegistry()
        self.identities.register_type(MODULE_TYPE, authority=self.identities.root, can_issue=True, durable=False)
        self.authority = self.identities.issue(MODULE_TYPE, issuer=self.identities.root)
        self.engine = NeuralEngine(identities=self.identities, authority=self.authority)
        self.addAsyncCleanup(self.engine.aclose)

    async def test_submission_runs_without_observers_and_late_join_is_terminal(self):
        operation = CountingOperation()
        request = self.engine.infer(operation)
        self.assertIsInstance(request.id, Identity)
        self.assertEqual(request.snapshot.request_id, request.id)
        self.assertNotEqual(request.id, str(request.id))
        record = self.identities.resolve(str(request.id))
        self.assertEqual((record.identity, record.type_id, record.issuer, record.state),
                         (request.id, REQUEST_TYPE, self.authority, 'active'))
        self.assertFalse(self.identities.definition(REQUEST_TYPE).can_issue)
        self.assertFalse(self.identities.definition(REQUEST_TYPE).durable)
        await operation.started.wait()
        await operation.push(7)
        self.assertEqual(request.snapshot.output, 7)
        operation.finish()
        self.assertEqual(await request.result(), 7)
        self.assertEqual(self.identities.resolve(request.id).state, 'retired')
        self.assertEqual(await request.result(), 7)

    async def test_core_start_binds_requests_to_the_core_registry(self):
        core = Core()
        engine = NeuralEngine()
        core.modules.add(NeuralEngineModule(engine))
        await core.modules.start()
        self.addAsyncCleanup(engine.aclose)
        operation = CountingOperation()
        request = engine.infer(operation)
        authority = core.modules.module('miax.neural').identity
        record = core.identities.resolve(request.id)
        self.assertEqual((record.type_id, record.issuer, record.state), (REQUEST_TYPE, authority, 'active'))
        self.assertIs(engine.identities, core.identities)
        operation.finish()
        await request.result()
        self.assertEqual(core.identities.resolve(request.id).state, 'retired')
        await core.modules.stop()
        events = [event async for event in request.events()]
        self.assertEqual(events, [request.snapshot])
        self.assertEqual(events[0].status, 'succeeded')
        self.assertLessEqual(events[0].receipt.submitted_at, events[0].receipt.started_at)
        self.assertLessEqual(events[0].receipt.started_at, events[0].receipt.finished_at)
        self.assertEqual(operation.runs, 1)
        self.assertTrue(operation.closed.is_set())

    async def test_independent_observers_and_atomic_snapshot_to_live_handoff(self):
        operation = CountingOperation()
        request = self.engine.infer(operation)
        async with aclosing(request.events()) as first, aclosing(request.events()) as second:
            first_events, second_events = [await anext(first)], [await anext(second)]
            self.assertEqual(first_events[0].output, 0)
            await operation.started.wait()
            await operation.push(7)
            async with aclosing(request.events()) as late:
                late_events = [await anext(late)]
                self.assertEqual(late_events[0].output, 7)
                await operation.push(11)
                operation.finish()
                first_events += [event async for event in first]
                second_events += [event async for event in second]
                late_events += [event async for event in late]
        self.assertEqual(first_events, second_events)
        for events in [first_events, second_events, late_events]:
            revisions = [event.revision for event in events]
            self.assertEqual(revisions, list(range(revisions[0], revisions[-1] + 1)))
            reconstructed = events[0].output + sum(
                event.delta for event in events if isinstance(event, InferenceDelta))
            self.assertEqual(reconstructed, 18)
            self.assertEqual(events[-1].output, 18)
            self.assertTrue(events[-1].terminal)
            self.assertTrue(all(event.request_id == request.id for event in events))
        self.assertEqual(await request.result(), 18)
        self.assertEqual(self.identities.resolve(request.id).state, 'retired')

    async def test_detaching_and_cancelling_waiters_do_not_cancel_execution(self):
        operation = CountingOperation()
        request = self.engine.infer(operation)
        async with aclosing(request.events()) as observer:
            await anext(observer)
        await operation.started.wait()
        waiter = asyncio.create_task(request.result())
        await asyncio.sleep(0)
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        observer = request.events()
        await anext(observer)
        pending = asyncio.create_task(anext(observer))
        await asyncio.sleep(0)
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        await observer.aclose()
        self.assertEqual(request.snapshot.status, 'running')
        await operation.push(4)
        operation.finish()
        self.assertEqual(await request.result(), 4)
        self.assertEqual(operation.runs, 1)

    async def test_slow_observer_disconnects_without_stalling_and_can_resubscribe(self):
        engine = NeuralEngine(observer_buffer=2)
        self.addAsyncCleanup(engine.aclose)
        operation = CountingOperation()
        request = engine.infer(operation)
        async with aclosing(request.events()) as slow:
            await anext(slow)
            await operation.started.wait()
            await operation.push(1)
            await operation.push(2)
            with self.assertRaises(ObserverLagged):
                await anext(slow)
        async with aclosing(request.events()) as fresh:
            self.assertEqual((await anext(fresh)).output, 3)
            await operation.push(4)
            operation.finish()
            events = [event async for event in fresh]
        self.assertEqual(events[-1].output, 7)
        self.assertEqual(await request.result(), 7)

    async def test_cancel_before_start_has_terminal_snapshot_without_running(self):
        operation = CountingOperation()
        request = self.engine.infer(operation)
        self.assertTrue(request.cancel())
        self.assertFalse(request.cancel())
        await request.aclose()
        with self.assertRaises(InferenceCancelled):
            await request.result()
        self.assertEqual(operation.runs, 0)
        self.assertIsNone(request.snapshot.receipt.started_at)
        self.assertIsNotNone(request.snapshot.receipt.finished_at)
        self.assertEqual(request.snapshot.error.code, 'inference_cancelled')
        self.assertEqual(self.identities.resolve(request.id).state, 'retired')
        self.assertIsInstance(request.snapshot.request_id, Identity)
        self.assertEqual([event async for event in request.events()], [request.snapshot])

    async def test_cancel_waits_for_upstream_cleanup_and_retains_partial_output(self):
        operation = CountingOperation()
        operation.cleanup_gate.clear()
        self.addCleanup(operation.cleanup_gate.set)
        request = self.engine.infer(operation)
        await operation.started.wait()
        await operation.push(9)
        request.cancel()
        await operation.cleanup_started.wait()
        cleanup = asyncio.create_task(request.aclose())
        await asyncio.sleep(0)
        self.assertFalse(cleanup.done())
        self.assertFalse(request.cancel())
        self.assertIsNone(request.snapshot.receipt.finished_at)
        self.assertEqual(self.identities.resolve(request.id).state, 'active')
        operation.cleanup_gate.set()
        await cleanup
        self.assertEqual(self.identities.resolve(request.id).state, 'retired')
        self.assertTrue(operation.closed.is_set())
        self.assertEqual(request.snapshot.status, 'cancelled')
        self.assertEqual(request.snapshot.output, 9)
        with self.assertRaises(InferenceCancelled):
            await request.result()

    async def test_failure_retains_partial_error_and_terminal_receipt(self):
        operation = CountingOperation()
        request = self.engine.infer(operation)
        self.assertEqual(self.identities.resolve(request.id).state, 'active')
        await operation.push(3)
        operation.inputs.put_nowait(ProviderError('response_interrupted', 'The response was interrupted.'))
        with self.assertRaises(ProviderError) as caught:
            await request.result()
        self.assertEqual(caught.exception.code, 'response_interrupted')
        terminal = [event async for event in request.events()]
        self.assertEqual(len(terminal), 1)
        self.assertEqual(terminal[0].output, 3)
        self.assertEqual(terminal[0].status, 'failed')
        self.assertEqual(self.identities.resolve(request.id).state, 'retired')
        self.assertIsNotNone(terminal[0].receipt.finished_at)
        self.assertTrue(operation.closed.is_set())

    async def test_unexpected_error_is_reported_without_private_diagnostics(self):
        operation = CountingOperation()
        request = self.engine.infer(operation)
        with self.assertLogs('miax.neural.request', level='ERROR') as logs:
            operation.inputs.put_nowait(RuntimeError('synthetic-private-diagnostic'))
            with self.assertRaises(ProviderError) as caught:
                await request.result()
        self.assertEqual(caught.exception.code, 'inference_failed')
        self.assertNotIn('synthetic-private-diagnostic', str(request.snapshot))
        self.assertNotIn('synthetic-private-diagnostic', ''.join(logs.output))

    async def test_concurrent_requests_and_module_shutdown_close_upstreams_before_transport(self):
        operations = [CountingOperation(), CountingOperation()]
        closed = []

        def close_transport():
            self.assertTrue(all(operation.closed.is_set() for operation in operations))
            closed.append(True)

        core = Core()
        core.modules.add(NeuralEngineModule(self.engine, close=close_transport))
        await core.modules.start()
        requests = [self.engine.infer(operation) for operation in operations]
        await asyncio.gather(*(operation.started.wait() for operation in operations))
        await operations[0].push(2)
        self.assertEqual([request.snapshot.output for request in requests], [2, 0])
        await core.modules.stop()
        self.assertEqual(closed, [True])
        self.assertTrue(all(request.snapshot.status == 'cancelled' for request in requests))
        self.assertEqual(self.engine._requests, set())
        with self.assertRaises(ProviderError) as caught:
            self.engine.infer(CountingOperation())
        self.assertEqual(caught.exception.code, 'engine_closed')

    async def test_buffered_producer_yields_to_observers_and_cancellation(self):
        class BufferedOperation:
            def initial_output(self):
                return 0

            def accumulate(self, output, delta):
                return output + delta

            async def run(self):
                for _ in range(200):
                    yield 1

        request = self.engine.infer(BufferedOperation())
        events = [event async for event in request.events()]
        self.assertEqual(sum(event.delta for event in events if isinstance(event, InferenceDelta)), 200)
        self.assertEqual(await request.result(), 200)

        request = self.engine.infer(BufferedOperation())
        async with aclosing(request.events()) as observer:
            async for event in observer:
                if isinstance(event, InferenceDelta):
                    request.cancel()
                    break
        await request.aclose()
        self.assertEqual(request.snapshot.status, 'cancelled')
        self.assertLess(request.snapshot.output, 200)


class TextOperationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = NeuralEngine()
        self.addAsyncCleanup(self.engine.aclose)

    async def test_captured_input_and_structured_complete_and_stream_results(self):
        class Provider:
            def __init__(self):
                self.seen = []

            async def discover(self):
                return ()

            async def capabilities(self, model):
                return Capabilities({'text.generate': 'supported'}, features={'tools': 'supported', 'streaming': 'supported'})

            async def generate(self, messages, *, model, tools, settings, stream):
                self.seen.append((messages, model, tools))
                yield 'Checking.'
                yield ToolCall('c', 'lookup', {'id': 7})

        provider = Provider()
        connection = ModelConnection('test', 'Test', 'controlled', provider)
        messages = [Message('user', 'Original')]
        parameters = {'type': 'object', 'properties': {'id': {'type': 'integer'}}}
        tools = [ToolSpec('lookup', 'Look up', parameters)]
        operation = TextGeneration(connection, 'm', messages, tools=tools, stream=False)
        messages.clear()
        parameters['properties'].clear()
        complete = await self.engine.infer(operation).result()
        streamed = await self.engine.infer(TextGeneration(
            connection, 'm', [Message('user', 'Original')], tools=provider.seen[0][2])).result()
        self.assertEqual(complete, streamed)
        self.assertEqual(complete.content, 'Checking.')
        self.assertEqual(complete.tool_calls, (ToolCall('c', 'lookup', {'id': 7}),))
        self.assertEqual(provider.seen[0][0], (Message('user', 'Original'),))
        self.assertEqual(provider.seen[0][2][0].parameters['properties'], {'id': {'type': 'integer'}})

    async def test_empty_invalid_and_truncated_streams_are_not_success(self):
        class Provider:
            async def discover(self):
                return ()

            async def capabilities(self, model):
                return Capabilities({'text.generate': 'supported'}, features={'streaming': 'supported'})

            async def generate(self, messages, *, model, tools, settings, stream):
                if model == 'empty':
                    yield ' '
                elif model == 'invalid':
                    yield 12
                else:
                    yield 'partial'
                    raise ProviderError('response_interrupted', 'The response was interrupted.')

        connection = ModelConnection('test', 'Test', 'controlled', Provider())
        for model, code in [('empty', 'empty_response'), ('invalid', 'invalid_response'),
                            ('truncated', 'response_interrupted')]:
            with self.subTest(model=model):
                request = self.engine.infer(TextGeneration(connection, model, ()))
                with self.assertRaises(ProviderError) as caught:
                    await request.result()
                self.assertEqual(caught.exception.code, code)
                self.assertEqual(request.snapshot.status, 'failed')

    async def test_requested_unsupported_tools_fail_before_provider_execution(self):
        class Provider:
            async def discover(self):
                return ()

            async def capabilities(self, model):
                return Capabilities({'text.generate': 'supported'},
                                    features={'streaming': 'supported', 'tools': 'unsupported'})

            async def generate(self, *args, **kwargs):
                raise AssertionError('Unsupported tools must not be silently omitted.')
                yield ''

        connection = ModelConnection('test', 'Test', 'controlled', Provider())
        request = self.engine.infer(TextGeneration(
            connection, 'm', (), tools=(ToolSpec('lookup', 'Look up'),)))
        with self.assertRaises(ProviderError) as caught:
            await request.result()
        self.assertEqual(caught.exception.code, 'capability_unsupported')
