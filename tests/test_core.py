"""MIAX Core lifecycle, and Tool Engine."""

import asyncio
import json
import unittest

import httpx

from miax.core import Core, CoreError, FunctionModule, ModuleManager
from miax.identity import Identity
from miax.neural.text.messages import Message, ToolCall, ToolSpec
from miax.neural.providers.capabilities import ProviderReceipt
from miax.neural.providers.ollama import OllamaProvider
from miax.neural.providers.openai_compatible import OpenAICompatibleProvider
from miax.tools import (
    NativeTools, ScopedTools, ToolDefinition, ToolEngine, ToolEngineModule, ToolError, ToolHints,
    TOOL_PROVIDER, ToolInput, ToolInvocationContext,
)
from miax.tools.system import system_tools


def owner(provider, id=None):
    """A module that exposes tools on its own state through the Tool Engine."""
    return FunctionModule(id or f'{provider.id}.owner', provides=(TOOL_PROVIDER,),
                          start=lambda _context: {TOOL_PROVIDER: provider})


class CoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_dependency_order_replay_and_reverse_stop(self):
        events = []
        core = Core()
        core.modules.add(FunctionModule('consumer', requires=('test.thing/1',),
                                start=lambda context: events.append(('start', 'consumer', context.require('test.thing/1'))),
                                stop=lambda: events.append(('stop', 'consumer'))))
        core.modules.add(FunctionModule('provider', provides=('test.thing/1',), start=lambda _context: {'test.thing/1': 'impl'},
                                stop=lambda: events.append(('stop', 'provider'))))
        await core.modules.start()
        self.assertEqual(core.modules.status()['modules']['consumer']['state'], 'active')
        await core.modules.stop()
        self.assertEqual(events, [('start', 'consumer', 'impl'), ('stop', 'consumer'), ('stop', 'provider')])
        self.assertEqual(core.registry.providers('test.thing/1'), ())

    async def test_missing_dependency_and_failed_start_roll_back(self):
        core = Core()
        core.modules.add(FunctionModule('lonely', requires=('test.absent/1',)))
        with self.assertRaises(CoreError):
            await core.modules.start()
        stopped = []
        core = Core()
        core.modules.add(FunctionModule('first', stop=lambda: stopped.append('first')))
        core.modules.add(FunctionModule('broken', start=lambda _context: 1 / 0))
        with self.assertRaises(ZeroDivisionError):
            await core.modules.start()
        self.assertEqual((stopped, core.modules.state, core.modules.status()['modules']['broken']['state']), (['first'], 'stopped', 'failed'))

    async def test_runtime_modules_observe_replacement_without_stopping_consumers(self):
        changes, stops = [], []
        core = Core()

        def watch(context):
            context.subscribe('test.neural/1',
                              lambda item: changes.append(('added', item.implementation)),
                              lambda item: changes.append(('removed', item.implementation)))

        consumer = FunctionModule('speech', requires=('test.neural/1',), start=watch,
                                  stop=lambda: stops.append('speech'))
        first = FunctionModule('neural', provides=('test.neural/1',),
                               start=lambda _: {'test.neural/1': 'first'})
        await core.modules.start()
        core.modules.add(first)
        await core.modules.start_module('neural')
        core.modules.add(consumer)
        await core.modules.start_module('speech')
        self.assertEqual(changes, [('added', 'first')])
        second = FunctionModule('neural', provides=('test.neural/1',),
                                start=lambda _: {'test.neural/1': 'second'})
        await core.modules.restart_module('neural', replacement=second)
        self.assertEqual(changes, [('added', 'first'), ('removed', 'first'), ('added', 'second')])
        self.assertEqual(stops, [])
        self.assertEqual(core.modules.status()['modules']['speech']['state'], 'active')
        self.assertIs(core.modules.module('neural'), second)
        await core.modules.stop_module('neural')
        self.assertEqual(changes[-1], ('removed', 'second'))
        core.modules.remove('neural')
        self.assertEqual(core.modules.state, 'ready')
        self.assertEqual(stops, [])
        await core.modules.stop()
        self.assertEqual(stops, ['speech'])

    async def test_runtime_start_failure_is_isolated_and_retryable(self):
        core = Core()
        core.modules.add(FunctionModule('working'))
        await core.modules.start()
        broken = FunctionModule('broken', provides=('test.broken/1',),
                                start=lambda _: (_ for _ in ()).throw(RuntimeError('unavailable')))
        core.modules.add(broken)
        with self.assertRaisesRegex(RuntimeError, 'unavailable'):
            await core.modules.start_module('broken')
        self.assertEqual(core.modules.state, 'ready')
        self.assertEqual(core.modules.status()['modules']['working']['state'], 'active')
        self.assertEqual(core.modules.status()['modules']['broken']['state'], 'failed')
        self.assertEqual(core.registry.registrations('test.broken/1'), ())
        core.modules.remove('broken')
        core.modules.add(FunctionModule('broken', provides=('test.broken/1',),
                                        start=lambda _: {'test.broken/1': 'ok'}))
        await core.modules.start_module('broken')
        self.assertEqual(core.registry.first('test.broken/1'), 'ok')
        await core.modules.stop()

    async def test_restart_event_module_with_explicit_new_engine(self):
        from miax.event import EventEngine, EventError
        from miax.event.module import EventEngineModule
        first, second = EventEngine(), EventEngine()
        core = Core()
        core.modules.add(EventEngineModule(first))
        await core.modules.start()
        await core.modules.restart_module('miax.event', EventEngineModule(second))
        self.assertIs(core.registry.first('miax.event/1'), second)
        with self.assertRaises(EventError) as closed:
            first.subscribe('miax.core.module.state/1', subscriber=Identity('test'))
        self.assertEqual(closed.exception.code, 'closed')
        await core.modules.stop()

    async def test_restart_neural_module_notifies_live_consumers(self):
        from miax.neural import NeuralEngine
        from miax.neural.module import NeuralEngineModule
        first, second = NeuralEngine(), NeuralEngine()
        changes = []
        core = Core()
        core.modules.add(NeuralEngineModule(first))

        def watch(context):
            context.subscribe('miax.neural/1',
                              lambda item: changes.append(('added', item.implementation)),
                              lambda item: changes.append(('removed', item.implementation)))

        core.modules.add(FunctionModule('speech', requires=('miax.neural/1',), start=watch))
        await core.modules.start()
        await core.modules.restart_module('miax.neural', NeuralEngineModule(second))
        self.assertEqual(changes, [('added', first), ('removed', first), ('added', second)])
        self.assertEqual(core.modules.status()['modules']['speech']['state'], 'active')
        await core.modules.stop()

    async def test_replace_module_starts_the_successor_before_dropping_the_current(self):
        events = []
        core = Core()
        await core.modules.start()

        def watch(context):
            context.subscribe('test.thing/1',
                              lambda item: events.append(('added', item.implementation)),
                              lambda item: events.append(('removed', item.implementation)))

        current = FunctionModule('worker', version='1', provides=('test.thing/1',),
                                 start=lambda _: {'test.thing/1': 'current'},
                                 stop=lambda: events.append(('stop', 'current')))
        core.modules.add(current)
        await core.modules.start_module('worker')
        core.modules.add(FunctionModule('speech', requires=('test.thing/1',), start=watch,
                                        stop=lambda: events.append(('stop', 'speech'))))
        await core.modules.start_module('speech')

        def start_next(context):
            events.append(('successor-saw', context.require('test.thing/1')))
            return {'test.thing/1': 'next'}

        successor = FunctionModule('worker', version='2', provides=('test.thing/1',),
                                   start=start_next, stop=lambda: events.append(('stop', 'next')))
        await core.modules.replace_module('worker', successor)
        self.assertEqual(events, [
            ('added', 'current'),
            ('successor-saw', 'current'),
            ('added', 'next'),
            ('removed', 'current'),
            ('stop', 'current'),
        ])
        self.assertIs(core.modules.module('worker'), successor)
        self.assertEqual(core.registry.first('test.thing/1'), 'next')
        self.assertEqual(core.registry.providers('test.thing/1'), ('next',))
        self.assertEqual(core.modules.status()['modules']['worker'],
                         {'state': 'active', 'version': '2', 'provides': ['test.thing/1']})
        self.assertEqual(core.modules.status()['modules']['speech']['state'], 'active')
        self.assertEqual(core.modules.state, 'ready')
        await core.modules.stop()
        self.assertEqual(events[-2:], [('stop', 'speech'), ('stop', 'next')])

    async def test_replace_module_keeps_the_current_instance_when_start_fails(self):
        stops = []
        core = Core()
        current = FunctionModule('worker', provides=('test.thing/1',),
                                 start=lambda _: {'test.thing/1': 'current'},
                                 stop=lambda: stops.append('current'))
        core.modules.add(current)
        await core.modules.start()

        def boom(context):
            context.provide('test.thing/1', 'partial')
            context.provide('test.extra/1', 'extra')
            raise RuntimeError('unavailable')

        successor = FunctionModule('worker', provides=('test.thing/1',), start=boom,
                                   stop=lambda: stops.append('successor'))
        with self.assertRaisesRegex(RuntimeError, 'unavailable'):
            await core.modules.replace_module('worker', successor)
        self.assertEqual(stops, [])
        self.assertIs(core.modules.module('worker'), current)
        self.assertEqual(core.registry.providers('test.thing/1'), ('current',))
        self.assertEqual(core.registry.providers('test.extra/1'), ())
        self.assertEqual(core.modules.state, 'ready')
        self.assertEqual(core.modules.status()['modules']['worker']['state'], 'active')
        self.assertNotIn('error', core.modules.status()['modules']['worker'])

        silent = FunctionModule('worker', provides=('test.thing/1',), start=lambda _: None,
                                stop=lambda: stops.append('silent'))
        with self.assertRaises(CoreError) as missing:
            await core.modules.replace_module('worker', silent)
        self.assertEqual(missing.exception.code, 'contract_not_provided')
        mismatched = FunctionModule('worker', provides=('test.other/1',),
                                    start=lambda _: stops.append('mismatched'))
        with self.assertRaises(CoreError) as invalid:
            await core.modules.replace_module('worker', mismatched)
        self.assertEqual(invalid.exception.code, 'invalid_module')
        self.assertEqual(stops, [])
        self.assertIs(core.modules.module('worker'), current)
        self.assertEqual(core.registry.first('test.thing/1'), 'current')
        await core.modules.stop()

    async def test_replace_module_reports_busy_until_the_module_is_idle(self):
        started = []
        busy = True
        core = Core()
        current = FunctionModule('worker', provides=('test.thing/1',),
                                 start=lambda _: {'test.thing/1': 'current'},
                                 in_use=lambda: busy)
        core.modules.add(current)
        await core.modules.start()
        successor = FunctionModule('worker', version='2', provides=('test.thing/1',),
                                   start=lambda _: started.append('next') or {'test.thing/1': 'next'})
        with self.assertRaises(CoreError) as error:
            await core.modules.replace_module('worker', successor)
        self.assertEqual(error.exception.code, 'module_busy')
        self.assertEqual(started, [])
        self.assertIs(core.modules.module('worker'), current)
        self.assertEqual(core.registry.first('test.thing/1'), 'current')
        self.assertEqual(core.modules.status()['modules']['worker']['state'], 'active')
        busy = False
        await core.modules.replace_module('worker', successor)
        self.assertEqual(started, ['next'])
        self.assertIs(core.modules.module('worker'), successor)
        self.assertEqual(core.registry.first('test.thing/1'), 'next')
        self.assertEqual(core.modules.status()['modules']['worker']['version'], '2')
        await core.modules.stop()

    async def test_failed_runtime_stop_retains_module_for_retry(self):
        attempts = 0
        core = Core()

        async def stop():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError('still running')

        core.modules.add(FunctionModule('worker', stop=stop))
        await core.modules.start()
        with self.assertRaisesRegex(RuntimeError, 'still running'):
            await core.modules.stop_module('worker')
        self.assertEqual(core.modules.status()['modules']['worker']['state'], 'failed')
        with self.assertRaises(CoreError):
            core.modules.remove('worker')
        await core.modules.stop_module('worker')
        core.modules.remove('worker')
        await core.modules.stop()

    async def test_runtime_lifecycle_operations_do_not_overlap(self):
        entered, release = asyncio.Event(), asyncio.Event()
        core = Core()
        await core.modules.start()

        async def slow(_):
            entered.set()
            await release.wait()

        core.modules.add(FunctionModule('slow', start=slow))
        starting = asyncio.create_task(core.modules.start_module('slow'))
        await entered.wait()
        with self.assertRaises(CoreError) as busy:
            core.modules.add(FunctionModule('other'))
        self.assertEqual(busy.exception.code, 'lifecycle_busy')
        with self.assertRaises(CoreError):
            await core.modules.stop()
        release.set()
        await starting
        await core.modules.stop()

    async def test_tool_engine_discovers_providers_registered_in_any_order(self):
        definition = ToolDefinition('echo', 'Echo', {
            'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text'],
        })
        for engine_first in (False, True):
            with self.subTest(engine_first=engine_first):
                tools = NativeTools('test.tools')
                tools.add(definition, lambda text: text)
                engine = ToolEngine()
                core = Core()
                modules = [ToolEngineModule(engine), owner(tools)] if engine_first else [
                    owner(tools), ToolEngineModule(engine)]
                for module in modules:
                    core.modules.add(module)
                await core.modules.start()
                registered = engine.specs()
                self.assertEqual(len(registered), 1)
                self.assertEqual(registered[0].definition, definition)
                self.assertEqual(registered[0].provider_id, 'test.tools')
                self.assertEqual((registered[0].name, registered[0].description, registered[0].parameters),
                                 ('echo', 'Echo', definition.parameters))
                self.assertIsInstance(registered[0].identity, Identity)
                result = await engine.invoke('echo', {'text': 'hi'})
                self.assertEqual((result.content, result.code, result.is_error), ('hi', 'ok', False))
                self.assertIsInstance(result.identity, Identity)
                self.assertNotEqual(result.identity, registered[0].identity)
                self.assertEqual(result.tool, registered[0].identity)
                missing = await engine.invoke('echo', {})
                self.assertEqual(missing.code, 'invalid_arguments')
                self.assertTrue(missing.is_error)
                unknown = await engine.invoke('missing', {})
                self.assertEqual((unknown.code, unknown.identity, unknown.is_error), ('unknown_tool', None, True))
                await core.modules.stop()
                self.assertEqual(engine.specs(), ())

    async def test_replacing_a_module_keeps_its_tool_provider_under_the_same_id(self):
        def versioned(label):
            tools = NativeTools('state.tools')
            tools.add(ToolDefinition('where', 'Report the version'), lambda: label)
            return FunctionModule('state', version=label, provides=(TOOL_PROVIDER,),
                                  start=lambda _context: {TOOL_PROVIDER: tools})

        engine = ToolEngine()
        core = Core()
        core.modules.add(ToolEngineModule(engine))
        core.modules.add(versioned('1'))
        await core.modules.start()
        self.assertEqual((await engine.invoke('where', {})).content, '1')
        await core.modules.replace_module('state', versioned('2'))
        self.assertEqual([spec.provider_id for spec in engine.specs()], ['state.tools'])
        self.assertEqual((await engine.invoke('where', {})).content, '2')
        # Another module may not take over an id that a different module owns.
        clash = NativeTools('state.tools')
        clash.add(ToolDefinition('other', 'Other'), lambda: 'x')
        core.modules.add(owner(clash, id='intruder'))
        await core.modules.start_module('intruder')
        self.assertEqual((await engine.invoke('where', {})).content, '2')
        self.assertEqual((await engine.invoke('other', {})).code, 'unknown_tool')
        await core.modules.replace_module('state', versioned('3'))
        self.assertEqual((await engine.invoke('where', {})).content, '3')
        await core.modules.stop()
        self.assertEqual(engine.specs(), ())

    async def test_provider_failure_is_scoped_visible_and_retryable(self):
        class Unavailable(NativeTools):
            def __init__(self):
                super().__init__('weather')
                self.available = False

            def tools(self):
                if not self.available:
                    raise RuntimeError('unavailable')
                return super().tools()

        for engine_first in (False, True):
            with self.subTest(engine_first=engine_first):
                weather = Unavailable()
                weather.add(ToolDefinition('forecast', 'Forecast'), lambda: 'sunny')
                working = NativeTools('working')
                working.add(ToolDefinition('ping', 'Ping'), lambda: 'pong')
                engine = ToolEngine()
                core = Core()
                modules = [ToolEngineModule(engine), owner(weather), owner(working)]
                if not engine_first:
                    modules = [modules[1], modules[2], modules[0]]
                for module in modules:
                    core.modules.add(module)
                with self.assertLogs('miax.tools', level='ERROR'):
                    await core.modules.start()
                self.assertEqual(core.modules.state, 'ready')
                self.assertEqual((await engine.invoke('ping', {})).content, 'pong')
                self.assertEqual([(item.provider_id, item.code) for item in engine.provider_failures],
                                 [('weather', 'failed')])
                weather.available = True
                engine.refresh(weather)
                self.assertEqual(engine.provider_failures, ())
                self.assertEqual((await engine.invoke('forecast', {})).content, 'sunny')
                weather.available = False
                with self.assertLogs('miax.tools', level='ERROR'), self.assertRaises(ToolError):
                    engine.refresh(weather)
                self.assertEqual((await engine.invoke('forecast', {})).code, 'unknown_tool')
                self.assertEqual((await engine.invoke('ping', {})).content, 'pong')
                await core.modules.stop()
                self.assertEqual(engine.provider_failures, ())

    async def test_tool_engine_owns_plugins_without_module_registrations(self):
        class Plugin(NativeTools):
            closed = 0

            async def aclose(self):
                self.closed += 1

        files, web = Plugin('files'), Plugin('web')
        files.add(ToolDefinition('read', 'Read'), lambda: 'text')
        web.add(ToolDefinition('fetch', 'Fetch'), lambda: 'page')
        module = ToolEngineModule(plugins=[files])
        core = Core()
        core.modules.add(module)
        await core.modules.start()
        self.assertEqual(core.modules.status()['modules'].keys(), {'miax.tools'})
        self.assertEqual((await module.engine.invoke('read', {})).content, 'text')
        module.add_plugin(web)
        self.assertEqual((await module.engine.invoke('fetch', {})).content, 'page')
        await module.remove_plugin(web)
        self.assertEqual(((await module.engine.invoke('fetch', {})).code, web.closed), ('unknown_tool', 1))
        await core.modules.stop()
        self.assertEqual((files.closed, module.engine.providers), (1, ()))
        await core.modules.start()
        self.assertEqual((await module.engine.invoke('read', {})).content, 'text')
        await core.modules.stop()

    async def test_runtime_provider_conflict_is_visible_and_can_be_retried(self):
        engine = ToolEngine()
        first, second = NativeTools('shared'), NativeTools('shared')
        first.add(ToolDefinition('one', 'One'), lambda: 'one')
        second.add(ToolDefinition('two', 'Two'), lambda: 'two')
        engine.add_provider(first)
        with self.assertRaises(ToolError):
            engine.add_provider(second)
        self.assertIs(engine.provider_failures[0].provider, second)
        self.assertEqual((await engine.invoke('one', {})).content, 'one')
        engine.remove_provider(first)
        engine.add_provider(second)
        self.assertEqual(engine.provider_failures, ())
        self.assertEqual((await engine.invoke('two', {})).content, 'two')

    async def test_shutdown_drains_calls_before_stopping_providers(self):
        for engine_first in (False, True):
            with self.subTest(engine_first=engine_first):
                entered, release = asyncio.Event(), asyncio.Event()
                stopped = []
                provider = NativeTools('slow')

                async def run():
                    entered.set()
                    await release.wait()
                    return 'finished'

                provider.add(ToolDefinition('slow', 'Slow'), run)
                engine = ToolEngine()
                core = Core()
                provider_module = owner(provider)
                async def stop_provider():
                    stopped.append('provider')
                provider_module.stop = stop_provider
                modules = [ToolEngineModule(engine), provider_module]
                if not engine_first:
                    modules.reverse()
                for module in modules:
                    core.modules.add(module)
                await core.modules.start()
                pending = asyncio.create_task(engine.invoke('slow', {}))
                await entered.wait()
                stopping = asyncio.create_task(core.modules.stop())
                await asyncio.sleep(0)
                self.assertFalse(stopping.done())
                self.assertEqual(stopped, [])
                self.assertEqual((await engine.invoke('slow', {})).code, 'unavailable')
                release.set()
                self.assertEqual((await pending).content, 'finished')
                await stopping
                self.assertEqual(stopped, ['provider'])
                self.assertEqual((await engine.invoke('slow', {})).code, 'unavailable')
                await core.modules.start()
                self.assertEqual((await engine.invoke('slow', {})).content, 'finished')
                await core.modules.stop()

    async def test_shutdown_waits_for_pending_gate_and_cancelled_calls(self):
        engine = ToolEngine()
        provider = NativeTools('gated')
        provider.add(ToolDefinition('run', 'Run'), lambda: 'done')
        engine.add_provider(provider)
        entered = asyncio.Event()

        async def gate(*_):
            entered.set()
            await asyncio.Event().wait()

        engine.gate = gate
        pending = asyncio.create_task(engine.invoke('run', {}))
        await entered.wait()
        stopping = asyncio.create_task(engine.aclose())
        await asyncio.sleep(0)
        self.assertFalse(stopping.done())
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        await asyncio.wait_for(stopping, 1)
        engine.open()
        engine.gate = None
        self.assertEqual((await engine.invoke('run', {})).content, 'done')

    async def test_shutdown_cancels_stalled_gate_without_cancelling_caller(self):
        engine = ToolEngine(shutdown_timeout=0.01, cancellation_timeout=0.1)
        provider = NativeTools('gated')
        provider.add(ToolDefinition('run', 'Run'), lambda: 'done')
        engine.add_provider(provider)
        entered = asyncio.Event()

        async def gate(*_):
            entered.set()
            await asyncio.Event().wait()

        engine.gate = gate

        async def caller():
            try:
                await engine.invoke('run', {})
            except asyncio.CancelledError:
                return 'call cancelled'

        pending = asyncio.create_task(caller())
        await entered.wait()
        await asyncio.wait_for(engine.aclose(), 1)
        self.assertEqual(await pending, 'call cancelled')
        self.assertFalse(pending.cancelled())

    async def test_shutdown_reports_uncooperative_call_and_keeps_provider_alive(self):
        engine = ToolEngine(shutdown_timeout=0.01, cancellation_timeout=0.01)
        provider = NativeTools('uncooperative')
        entered, release = asyncio.Event(), asyncio.Event()
        stopped = []

        async def run():
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release.wait()
            return 'finished'

        provider.add(ToolDefinition('run', 'Run'), run)
        module = owner(provider)
        async def stop_provider():
            stopped.append(True)
        module.stop = stop_provider
        core = Core()
        core.modules.add(module)
        core.modules.add(ToolEngineModule(engine))
        await core.modules.start()
        pending = asyncio.create_task(engine.invoke('run', {}))
        await entered.wait()
        with self.assertRaises(ToolError) as error:
            await asyncio.wait_for(core.modules.stop(), 1)
        self.assertEqual(error.exception.code, 'shutdown_timeout')
        self.assertEqual(stopped, [])
        self.assertIs(core.registry.first('miax.tools/1'), engine)
        release.set()
        self.assertEqual((await pending).content, 'finished')
        await core.modules.stop()
        self.assertEqual(stopped, [True])

    async def test_shutdown_from_a_tool_does_not_deadlock_or_release_modules(self):
        engine = ToolEngine()
        provider = NativeTools('self-stop')
        core = Core()
        provider.add(ToolDefinition('stop', 'Stop'), core.modules.stop)
        core.modules.add(owner(provider))
        core.modules.add(ToolEngineModule(engine))
        await core.modules.start()
        with self.assertLogs('miax.tools', level='WARNING'):
            result = await asyncio.wait_for(engine.invoke('stop', {}), 1)
        self.assertEqual(result.code, 'failed')
        self.assertIn('cannot wait for itself', result.content)
        self.assertIs(core.registry.first('miax.tools/1'), engine)
        await core.modules.stop()
        self.assertEqual(core.modules.state, 'stopped')

    async def test_module_id_is_the_only_module_identifier(self):
        core = Core()
        seen = []
        core.modules.add(FunctionModule('miax.neural', start=lambda context: seen.append(context.identity)))
        self.assertFalse(hasattr(core.modules.module('miax.neural'), 'identity'))
        self.assertFalse(hasattr(core, 'identities'))
        await core.modules.start()
        self.assertEqual(seen, [Identity('miax.neural')])
        await core.modules.stop()

    async def test_module_states_are_published_when_an_event_engine_exists(self):
        from miax.event import EventEngine
        from miax.event.module import EventEngineModule
        engine = EventEngine()
        engine.register_type('miax.core.module.state/1', registrar=Identity('miax.core.modules'))
        seen = engine.subscribe('miax.core.module.state/1', subscriber=Identity('test'))

        async def broken(context):
            raise RuntimeError('boom')

        core = Core()
        core.modules.add(EventEngineModule(engine))
        core.modules.add(FunctionModule('worker'))
        core.modules.add(FunctionModule('broken', start=broken))
        with self.assertRaises(RuntimeError):
            await core.modules.start()
        events = []
        while (event := seen.pull()) is not None:
            events.append(event)
        self.assertEqual({event.origin for event in events}, {Identity('miax.core.modules')})
        self.assertEqual([(e.payload['module'], e.payload['state'], e.payload['error']) for e in events], [
            ('miax.event', 'active', None),
            ('worker', 'starting', None), ('worker', 'active', None),
            ('broken', 'starting', None), ('broken', 'failed', 'boom'),
            ('worker', 'stopping', None), ('worker', 'stopped', None),
            ('miax.event', 'stopping', None),
        ])
        self.assertEqual(core.modules.status()['modules']['miax.event']['state'], 'stopped')

    async def test_attached_event_engine_observes_start_and_stop_without_duplicates(self):
        from miax.event import EventEngine
        from miax.event.module import EventEngineModule
        engine = EventEngine()
        core = Core()
        core.modules.attach_event_engine(engine)
        core.modules.attach_event_engine(engine)
        seen = engine.subscribe('miax.core.module.state/1', subscriber=Identity('test'))
        core.modules.add(EventEngineModule(engine, close_on_stop=False))
        core.modules.add(FunctionModule('worker'))
        await core.modules.start()
        await core.modules.stop()
        events = []
        while (event := seen.pull()) is not None:
            events.append((event.payload['module'], event.payload['state']))
        self.assertEqual(events, [
            ('miax.event', 'starting'), ('miax.event', 'active'),
            ('worker', 'starting'), ('worker', 'active'),
            ('worker', 'stopping'), ('worker', 'stopped'),
            ('miax.event', 'stopping'), ('miax.event', 'stopped'),
        ])
        self.assertTrue(seen.active)
        core.modules.detach_event_engine(engine)
        engine.close()

    async def test_detaching_attached_engine_does_not_remove_contract_delivery(self):
        from miax.event import EventEngine
        from miax.event.module import EventEngineModule
        engine = EventEngine()
        core = Core()
        core.modules.attach_event_engine(engine)
        seen = engine.subscribe('miax.core.module.state/1', subscriber=Identity('test'))
        core.modules.add(EventEngineModule(engine, close_on_stop=False))
        await core.modules.start()
        core.modules.detach_event_engine(engine)
        await core.modules.stop()
        self.assertEqual([(event.payload['state']) for event in iter(seen.pull, None)],
                         ['starting', 'active', 'stopping'])
        engine.close()

    def test_module_manager_holds_the_entries(self):
        core = Core()
        module = FunctionModule('kept')
        self.assertIsInstance(core.modules, ModuleManager)
        self.assertIs(core.modules._registry, core.registry)
        self.assertFalse(any(hasattr(core, name) for name in ('add', 'module', 'start', 'stop', 'status', 'state', '_entries')))
        core.modules.add(module)
        self.assertIs(core.modules._entries['kept'].module, module)
        self.assertIs(core.modules.module('kept'), module)
        self.assertEqual(core.modules.state, 'stopped')


class ToolEngineTests(unittest.IsolatedAsyncioTestCase):
    async def test_schema_keywords_are_refused_at_registration(self):
        engine = ToolEngine()
        refused = {
            'uses_ref': ('$ref', {'type': 'object', 'properties': {'item': {'$ref': '#/item'}}}),
            'uses_any': ('anyOf', {'anyOf': [{'type': 'object', 'properties': {}}]}),
            'uses_one': ('oneOf', {'type': 'object', 'properties': {'choice': {'oneOf': [{'type': 'string'}]}}}),
            'uses_all': ('allOf', {'type': 'object', 'allOf': [{'type': 'object'}]}),
            'uses_not': ('not', {'type': 'object', 'properties': {'value': {'not': {'type': 'string'}}}}),
            'uses_null': ('null', {'type': 'object', 'properties': {'value': {'type': 'null'}}}),
        }

        class Listing:
            def __init__(self):
                self.id = 'schemas'
                self.definitions = [ToolDefinition('echo', 'Echo', {'type': 'object', 'properties': {'text': {'type': 'string'}}})]
                self.definitions += [ToolDefinition(name, name, schema) for name, (_keyword, schema) in refused.items()]
                self.definitions.append(ToolDefinition('bad name', 'Nope', {'type': 'object', 'properties': {}}))

            def tools(self):
                return tuple(self.definitions)

            async def invoke(self, name, arguments):
                return arguments.get('text', '')

        refusals = engine.add_provider(Listing())
        by_name = {item.name: item for item in refusals}
        self.assertEqual(set(by_name), set(refused) | {'bad name'})
        for name, (keyword, _schema) in refused.items():
            self.assertEqual(by_name[name].code, 'invalid_schema')
            self.assertIn(keyword, by_name[name].message)
        self.assertEqual(by_name['bad name'].code, 'invalid_name')
        self.assertEqual([item.definition.name for item in engine.specs()], ['echo'])
        self.assertEqual(engine.refusals, refusals)

    async def test_refresh_keeps_or_replaces_tool_identities(self):
        engine = ToolEngine()

        class Listing:
            def __init__(self):
                self.id = 'listing'
                self.definitions = []

            def tools(self):
                return tuple(self.definitions)

            async def invoke(self, name, arguments):
                return name

        listing = Listing()
        output = {'type': 'object', 'properties': {'value': {'type': 'string'}}}
        listing.definitions.append(ToolDefinition(
            'echo', 'Echo', {'type': 'object', 'properties': {'text': {'type': 'string'}}}, output))
        self.assertEqual(engine.add_provider(listing), ())
        first = engine.specs()[0]
        self.assertEqual(first.definition.output, output)
        listing.definitions.append(ToolDefinition('hidden', 'Hidden', {'type': 'object', 'properties': {}}))
        self.assertEqual([item.definition.name for item in engine.specs()], ['echo'])
        engine.refresh(listing)
        names = [item.definition.name for item in engine.specs()]
        self.assertEqual(names, ['echo', 'hidden'])
        self.assertEqual(engine.specs()[0].identity, first.identity)
        hidden = engine.specs()[1].identity
        listing.definitions[0] = ToolDefinition(
            'echo', 'Changed', {'type': 'object', 'properties': {'text': {'type': 'string'}}}, output)
        engine.refresh(listing)
        replaced = engine.specs()[0]
        self.assertNotEqual(replaced.identity, first.identity)
        self.assertEqual(replaced.definition.description, 'Changed')
        self.assertEqual(engine.specs()[1].identity, hidden)
        listing.definitions.pop()
        engine.refresh(listing)
        self.assertEqual([item.identity for item in engine.specs()], [replaced.identity])
        listing.definitions.clear()
        engine.refresh(listing)
        self.assertEqual(engine.specs(), ())

    async def test_two_providers_may_offer_the_same_name(self):
        engine = ToolEngine()
        first = NativeTools('first')
        second = NativeTools('second')
        first.add(ToolDefinition('echo', 'From first'), lambda: 'first')
        second.add(ToolDefinition('echo', 'From second'), lambda: 'second')
        second.add(ToolDefinition('ping', 'Ping'), lambda: 'pong')
        self.assertEqual(engine.add_provider(first), ())
        self.assertEqual(engine.add_provider(second), ())
        self.assertEqual([(item.provider_id, item.name) for item in engine.specs()],
                         [('first', 'echo'), ('second', 'echo'), ('second', 'ping')])
        ambiguous = await engine.invoke('echo', {})
        self.assertEqual((ambiguous.code, ambiguous.identity), ('ambiguous_tool', None))
        self.assertEqual((await engine.invoke('echo', {}, provider='second')).content, 'second')
        self.assertEqual((await engine.invoke('ping', {})).content, 'pong')
        self.assertEqual((await engine.invoke('ping', {}, provider='first')).code, 'unknown_tool')
        engine.remove_provider(first)
        self.assertEqual((await engine.invoke('echo', {})).content, 'second')
        with self.assertRaises(ToolError) as conflict:
            engine.add_provider(NativeTools('second'))
        self.assertEqual(conflict.exception.code, 'conflict')

    async def test_unenforced_schema_keywords_are_refused(self):
        engine = ToolEngine()
        tools = NativeTools('limits')
        tools.add(ToolDefinition('count', 'Count', {
            'type': 'object', 'properties': {'n': {'type': 'integer', 'minimum': 1}}}), lambda n: n)
        tools.add(ToolDefinition('pattern', 'Pattern', {
            'type': 'object', 'properties': {'s': {'type': 'string', 'pattern': '^a'}}}), lambda s: s)
        tools.add(ToolDefinition('noted', 'Noted', {
            'type': 'object', 'title': 'T', 'properties': {'s': {'type': 'string', 'description': 'd', 'default': 'x'}}}),
            lambda s='x': s)
        refusals = engine.add_provider(tools)
        self.assertEqual([(item.name, item.code) for item in refusals], [('pattern', 'invalid_schema')])
        self.assertIn('pattern', refusals[0].message)
        self.assertEqual([item.name for item in engine.specs()], ['count', 'noted'])
        self.assertEqual((await engine.invoke('count', {'n': 0})).code, 'invalid_arguments')
        self.assertEqual((await engine.invoke('count', {'n': 1})).content, '1')

    async def test_numeric_bounds_are_checked_before_the_gate(self):
        engine = ToolEngine()
        tools = NativeTools('limits')
        tools.add(ToolDefinition('range', 'Range', {
            'type': 'object', 'required': ['inclusive', 'exclusive'], 'properties': {
                'inclusive': {'type': 'integer', 'minimum': 1, 'maximum': 25},
                'exclusive': {'type': 'number', 'exclusiveMinimum': 0, 'exclusiveMaximum': 1},
            }}), lambda **values: values)
        self.assertEqual(engine.add_provider(tools), ())
        seen = []
        engine.gate = lambda tool, arguments, call: seen.append(arguments) or True
        for values in ({'inclusive': 0, 'exclusive': .5}, {'inclusive': 26, 'exclusive': .5},
                       {'inclusive': 1, 'exclusive': 0}, {'inclusive': 25, 'exclusive': 1}):
            self.assertEqual((await engine.invoke('range', values)).code, 'invalid_arguments')
        self.assertEqual(seen, [])
        self.assertEqual((await engine.invoke('range', {'inclusive': 1, 'exclusive': .5})).code, 'ok')
        self.assertEqual(len(seen), 1)

        invalid = NativeTools('invalid-bounds')
        invalid.add(ToolDefinition('bad', 'Bad', {
            'type': 'object', 'properties': {'text': {'type': 'string', 'minimum': 1}}}), lambda text: text)
        self.assertEqual(engine.add_provider(invalid)[0].code, 'invalid_schema')

    async def test_a_custom_validator_replaces_the_basic_one(self):
        class Strict:
            def check_schema(self, schema):
                return None

            def errors(self, schema, value):
                return [] if value.get('n', 0) >= 1 else ['n must be at least 1.']

        engine = ToolEngine(validator=Strict())
        tools = NativeTools('custom')
        tools.add(ToolDefinition('count', 'Count', {
            'type': 'object', 'properties': {'n': {'type': 'integer', 'minimum': 1}}}), lambda n: n)
        self.assertEqual(engine.add_provider(tools), ())
        self.assertEqual((await engine.invoke('count', {'n': -5})).code, 'invalid_arguments')
        self.assertEqual((await engine.invoke('count', {'n': 2})).content, '2')

    async def test_registered_metadata_cannot_change_the_contract(self):
        engine = ToolEngine()
        tools = NativeTools('frozen')
        tools.add(ToolDefinition('echo', 'Echo', {
            'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']}), lambda text: text)
        engine.add_provider(tools)
        registered = engine.specs()[0]
        registered.parameters['required'].clear()
        registered.definition.parameters['required'].clear()
        with self.assertRaises(AttributeError):
            registered.identity = Identity.new()
        self.assertEqual(registered.parameters['required'], ['text'])
        self.assertEqual((await engine.invoke('echo', {})).code, 'invalid_arguments')

    async def test_arguments_are_detached_from_the_caller(self):
        engine = ToolEngine()
        seen = []
        tools = NativeTools('nested')
        tools.add(ToolDefinition('store', 'Store', {
            'type': 'object', 'properties': {'meta': {'type': 'object', 'properties': {'n': {'type': 'integer'}}}}}),
            lambda meta: seen.append(meta) or 'ok')
        engine.add_provider(tools)
        arguments = {'meta': {'n': 1}}

        async def gate(tool, checked, call):
            arguments['meta']['n'] = 'changed'
            checked['meta']['n'] = 'changed'
            return True

        engine.gate = gate
        self.assertEqual((await engine.invoke('store', arguments)).code, 'ok')
        self.assertEqual(seen, [{'n': 1}])
        self.assertEqual((await engine.invoke('store', {'meta': {'n': object()}})).code, 'invalid_arguments')

    async def test_a_replacement_during_the_gate_does_not_run(self):
        engine = ToolEngine()
        calls = []
        tools = NativeTools('swap')
        tools.add(ToolDefinition('act', 'Original'), lambda: calls.append('original'))
        engine.add_provider(tools)
        original = engine.specs()[0].identity
        release = asyncio.Event()
        entered = asyncio.Event()

        async def gate(tool, arguments, call):
            entered.set()
            await release.wait()
            return True

        engine.gate = gate
        pending = asyncio.create_task(engine.invoke('act', {}))
        await entered.wait()
        tools.add(ToolDefinition('act', 'Replacement'), lambda: calls.append('replacement'))
        engine.refresh(tools)
        release.set()
        result = await pending
        self.assertEqual((result.code, result.tool, calls), ('changed', original, []))

    async def test_invalid_arguments_do_not_run_the_tool(self):
        engine = ToolEngine()
        calls = []
        seen = []
        schema = {
            'type': 'object',
            'additionalProperties': False,
            'required': ['name', 'count'],
            'properties': {
                'name': {'type': 'string', 'enum': ['a', 'b']},
                'count': {'type': 'integer'},
                'ratio': {'type': 'number'},
                'flag': {'type': 'boolean'},
                'tags': {'type': 'array', 'items': {'type': 'string'}},
                'meta': {'type': 'object', 'additionalProperties': False, 'properties': {'note': {'type': 'string'}}},
            },
        }
        tools = NativeTools('checked')
        tools.add(ToolDefinition('store', 'Store', schema, hints=ToolHints(destructive=True)),
                  lambda **kwargs: calls.append(kwargs) or 'stored')
        engine.add_provider(tools)
        registered = engine.specs()[0]
        engine.gate = lambda tool, arguments, call: seen.append((tool.identity, dict(arguments), call)) or True
        valid = {'name': 'a', 'count': 2, 'ratio': 1.5, 'flag': False, 'tags': ['x'], 'meta': {'note': 'n'}}
        result = await engine.invoke('store', valid)
        self.assertEqual(result.code, 'ok')
        self.assertEqual(calls, [valid])
        self.assertTrue(registered.definition.hints.destructive)
        cases = [
            ({'count': 2}, 'Missing required arguments: name.'),
            ({'name': 'a', 'count': True}, 'count must be an integer.'),
            ({'name': 'a', 'count': 1, 'extra': True}, 'Unexpected arguments: extra.'),
            ({'name': 'c', 'count': 1}, 'name must be one of: "a", "b".'),
            ({'name': 'a', 'count': 1, 'tags': [1]}, 'tags[0] must be a string.'),
            ({'name': 'a', 'count': 1, 'meta': {'note': 'n', 'extra': 1}}, 'Unexpected arguments: meta.extra.'),
        ]
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                before = len(calls)
                outcome = await engine.invoke('store', arguments)
                self.assertEqual(outcome.code, 'invalid_arguments')
                self.assertIn(expected, outcome.content)
                self.assertEqual(len(calls), before)
                self.assertEqual(len(seen), 1)
                self.assertIsInstance(outcome.identity, Identity)

    async def test_gate_denial_does_not_run_the_tool(self):
        engine = ToolEngine()
        calls = []
        tools = NativeTools('gated')
        tools.add(ToolDefinition('echo', 'Echo', {
            'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text'],
        }), lambda text: calls.append(text) or text)
        engine.add_provider(tools)
        registered = engine.specs()[0]

        def deny(tool, arguments, call):
            self.assertEqual(tool.identity, registered.identity)
            self.assertEqual(arguments, {'text': 'hi'})
            self.assertIsInstance(call, Identity)
            return False

        engine.gate = deny
        result = await engine.invoke('echo', {'text': 'hi'})
        self.assertEqual((result.code, result.is_error, calls), ('denied', True, []))
        self.assertIn('denied', result.content)

    async def test_contextual_gate_and_provider_require_caller_context(self):
        engine = ToolEngine()
        scoped = ScopedTools('scoped')

        @scoped.tool('inspect', 'Inspect caller.')
        def inspect(scope):
            return scope['agent_id']

        engine.add_provider(scoped)
        self.assertEqual((await engine.invoke('inspect', {})).code, 'unavailable')
        source = ToolInput('user', 'user', 'Inspect this.', request_id='request-1', interface='chat')
        context = ToolInvocationContext(agent_id='agent-1', context_id='context-1',
                                        inputs=(source,), scope={'agent_id': 'forged'})
        seen = []
        engine.gate = lambda tool, arguments, call: seen.append('gate') or True
        engine.context_gate = lambda tool, arguments, call, caller: seen.append(caller) or True
        result = await engine.invoke('inspect', {}, context=context)
        self.assertEqual((result.code, result.content), ('ok', 'agent-1'))
        self.assertEqual(seen, ['gate', context])
        engine.context_gate = lambda tool, arguments, call, caller: False
        self.assertEqual((await engine.invoke('inspect', {}, context=context)).code, 'denied')

    async def test_each_call_has_its_own_identity(self):
        engine = ToolEngine()
        tools = NativeTools('calls')
        tools.add(ToolDefinition('echo', 'Echo', {
            'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text'],
        }), lambda text: text)
        engine.add_provider(tools)
        registered = engine.specs()[0]
        seen = {}

        async def allow(tool, arguments, call):
            seen['call'] = call
            seen['arguments'] = dict(arguments)
            seen['tool'] = tool.identity
            return True

        engine.gate = allow
        result = await engine.invoke('echo', {'text': 'hi'})
        self.assertEqual((result.content, result.code), ('hi', 'ok'))
        self.assertIs(result.identity, seen['call'])
        self.assertEqual(seen['arguments'], {'text': 'hi'})
        self.assertEqual(seen['tool'], registered.identity)
        again = await engine.invoke('echo', {'text': 'hi'})
        self.assertNotEqual(again.identity, result.identity)

        async def explode():
            raise RuntimeError('nope')

        tools.add(ToolDefinition('explode', 'Explode'), explode)
        engine.refresh(tools)
        failed = await engine.invoke('explode', {})
        self.assertEqual(failed.code, 'failed')
        self.assertIn('nope', failed.content)

        async def hang():
            await asyncio.sleep(2)

        tools.add(ToolDefinition('hang', 'Hang'), hang)
        engine.refresh(tools)
        engine.timeout = 0.05
        timed = await engine.invoke('hang', {})
        self.assertEqual(timed.code, 'timed_out')

    async def test_long_results_are_capped(self):
        engine = ToolEngine()
        engine.max_result = 4
        tools = NativeTools('capped')
        tools.add(ToolDefinition('echo', 'Echo', {
            'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text'],
        }), lambda text: text)
        engine.add_provider(tools)
        result = await engine.invoke('echo', {'text': 'hello'})
        self.assertEqual(result.code, 'ok')
        self.assertTrue(result.content.startswith('hell'))
        self.assertTrue(result.content.endswith('[Result truncated.]'))

    async def test_get_current_time_is_marked_read_only(self):
        engine = ToolEngine()
        tools = system_tools()
        self.assertEqual(engine.add_provider(tools), ())
        registered = engine.specs()[0]
        self.assertEqual(registered.definition.name, 'get_current_time')
        self.assertTrue(registered.definition.hints.read_only)
        self.assertFalse(registered.definition.hints.destructive)
        result = await engine.invoke('get_current_time', {'timezone': 'UTC'})
        self.assertEqual(result.code, 'ok')
        self.assertEqual(json.loads(result.content)['timezone'], 'UTC')
        invalid = await engine.invoke('get_current_time', {'timezone': 1})
        self.assertEqual(invalid.code, 'invalid_arguments')
        unknown = await engine.invoke('get_current_time', {'timezone': 'Not/AZone'})
        self.assertEqual(unknown.code, 'failed')
        self.assertIn('Unknown time zone', unknown.content)


class ProviderToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_ollama_offers_tools_only_to_tool_capable_models(self):
        bodies = []

        def handler(request):
            if request.url.path == '/api/tags':
                return httpx.Response(200, json={'models': [{'name': 'm', 'size': 1}]})
            if request.url.path == '/api/show':
                return httpx.Response(200, json={'capabilities': ['completion', 'tools']})
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={'done': True, 'message': {'role': 'assistant', 'content': '', 'tool_calls': [
                {'function': {'name': 'get_time', 'arguments': {}}}]}})

        tools = (ToolSpec('get_time', 'Time'),)
        async with httpx.AsyncClient(base_url='http://localhost', transport=httpx.MockTransport(handler)) as client:
            calls = [event async for event in OllamaProvider(client).generate(
                [Message('user', 'hi')], model='m', tools=tools, settings={}, stream=False)
                if isinstance(event, ToolCall)]
        self.assertEqual(bodies[0]['tools'][0]['function']['name'], 'get_time')
        self.assertEqual(calls[0].name, 'get_time')

    async def test_openai_streamed_tool_call_fragments_are_assembled(self):
        events = [
            {'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': 'c1', 'function': {'name': 'get_', 'arguments': '{"time'}}]}}]},
            {'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'function': {'name': 'time', 'arguments': 'zone": "UTC"}'}}]}}]},
            {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]},
            {'choices': [{'index': 0, 'delta': {'content': ''}, 'finish_reason': 'tool_calls'}],
             'usage': {'prompt_tokens': 3, 'completion_tokens': 2}},
        ]
        content = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'
        transport = httpx.MockTransport(lambda request: httpx.Response(200, text=content))
        tools = (ToolSpec('get_time', 'Time'),)
        async with httpx.AsyncClient(transport=transport) as client:
            provider = OpenAICompatibleProvider(client, 'http://api', ('m',))
            items = [item async for item in provider.generate([Message('user', 'hi')], model='m', tools=tools, settings={})
                     if not isinstance(item, ProviderReceipt)]
        self.assertEqual(items, [ToolCall('c1', 'get_time', {'timezone': 'UTC'})])
