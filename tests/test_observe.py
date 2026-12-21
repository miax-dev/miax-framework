import asyncio
import json
import logging
import logging.handlers
import queue
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from miax import observe
from miax.agents import AgentRuntime, ProfileRegistry
from miax.context import ContextService, InMemoryStore
from miax.neural import NeuralEngine
from miax.neural.providers.contracts import ModelConnection
from miax.neural.text.messages import ToolCall
from miax.tools import NativeTools, ToolEngine

from test_agents import Scripted, profile

CONTRACTS = Path(__file__).resolve().parents[1] / 'docs' / 'contracts'


class Capture(logging.Handler):
    """Collects formatted records from a logger tree."""

    def __init__(self, *names):
        super().__init__(logging.DEBUG)
        self.setFormatter(observe.JsonFormatter('test'))
        self.addFilter(observe.ContextFilter())
        self.records = []
        self._loggers = [logging.getLogger(name) for name in names or ('miax',)]

    def emit(self, record):
        self.records.append(json.loads(self.format(record)))

    def __enter__(self):
        self._levels = []
        for logger in self._loggers:
            self._levels.append(logger.level)
            logger.setLevel(logging.DEBUG)
            logger.addHandler(self)
        return self

    def __exit__(self, *error):
        for logger, level in zip(self._loggers, self._levels):
            logger.removeHandler(self)
            logger.setLevel(level)

    def events(self, name):
        return [record for record in self.records if record['event'] == name]


class SpanTests(unittest.TestCase):
    def test_nested_steps_share_a_trace_and_link_parents(self):
        with Capture() as capture:
            with observe.span('outer', request_id='r1') as outer:
                with observe.span('inner', size=3):
                    pass
        inner, finished = capture.records
        self.assertEqual(inner['trace_id'], finished['trace_id'])
        self.assertEqual(inner['parent_span_id'], outer.context.span_id)
        self.assertEqual(inner['request_id'], 'r1')
        self.assertEqual(inner['attributes'], {'size': 3, 'outcome': 'ok'})
        self.assertIn('duration_ms', finished)
        self.assertIsNone(observe.current())

    def test_an_unexpected_exception_is_recorded_once_with_its_stack_and_re_raised(self):
        with Capture() as capture, self.assertRaises(KeyError):
            with observe.span('step'):
                raise KeyError('missing')
        (record,) = capture.records
        self.assertEqual((record['level'], record['error']['type']), ('error', 'KeyError'))
        self.assertIn('Traceback', record['error']['stack'])

    def test_a_typed_failure_is_a_warning_without_a_stack(self):
        class Refused(Exception):
            code = 'refused'

        with Capture() as capture, self.assertRaises(Refused):
            with observe.span('step'):
                raise Refused('no')
        (record,) = capture.records
        self.assertEqual(record['level'], 'warning')
        self.assertEqual((record['error']['type'], record['error']['code']), ('Refused', 'refused'))
        self.assertNotIn('stack', record['error'])

    def test_a_failure_recorded_with_fail_is_kept_when_a_wrapping_error_is_raised(self):
        class Wrapped(Exception):
            code = 'load_failed'

        with Capture() as capture, self.assertRaises(Wrapped):
            with observe.span('step') as step:
                try:
                    raise ImportError('module code')
                except ImportError as cause:
                    step.fail('load_failed', cause)
                    raise Wrapped('could not load') from cause
        (record,) = capture.records
        self.assertEqual((record['level'], record['error']['type']), ('error', 'ImportError'))
        self.assertIn('stack', record['error'])

    def test_a_linked_trace_is_new_and_names_its_origin(self):
        with Capture() as capture:
            with observe.span('request', request_id='r1') as origin:
                with observe.span('background', new_trace=True, link=origin.context):
                    pass
        background = capture.events('background')[0]
        self.assertNotEqual(background['trace_id'], origin.context.trace_id)
        self.assertEqual(background['link_trace_id'], origin.context.trace_id)
        self.assertNotIn('request_id', background)

    def test_traceparent_round_trip_and_rejection(self):
        with observe.span('step') as step:
            header = observe.traceparent()
        parsed = observe.parse_traceparent(header)
        self.assertEqual((parsed.trace_id, parsed.span_id), (step.context.trace_id, step.context.span_id))
        for invalid in (None, '', '00-abc-def-01', '00-' + '0' * 32 + '-' + '1' * 16 + '-01'):
            self.assertIsNone(observe.parse_traceparent(invalid))

    def test_slow_steps_are_warnings(self):
        observe.set_slow_thresholds({'slow.step': 0})
        self.addCleanup(observe.set_slow_thresholds, {})
        with Capture() as capture:
            with observe.span('slow.step', level=logging.DEBUG):
                pass
        (record,) = capture.records
        self.assertEqual(record['level'], 'warning')
        self.assertTrue(record['attributes']['slow'])

    def test_context_is_captured_before_a_queue_moves_the_record(self):
        records = queue.Queue()
        handler = logging.handlers.QueueHandler(records)
        handler.addFilter(observe.ContextFilter())
        logger = logging.getLogger('miax.test.queue')
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        self.addCleanup(logger.removeHandler, handler)
        with observe.span('step') as step:
            logger.info('inside')
        record = records.get_nowait()
        formatted = observe.record_fields(record, 'test')
        self.assertEqual((formatted['trace_id'], formatted['span_id']), (step.context.trace_id, step.context.span_id))


class RecordTests(unittest.TestCase):
    def test_secrets_are_redacted_but_metadata_is_kept(self):
        logger = logging.getLogger('miax.test.redact')
        with Capture('miax.test.redact') as capture:
            logger.warning('key sk-abcdefghijklmnopqrstuvwx and password=hunter2 and Bearer abc123def456ghi', extra={
                'attributes': {'api_key': 'x', 'tokens_in': 12, 'nested': {'access_token': 'y'}}})
        (record,) = capture.records
        self.assertNotIn('sk-abc', record['message'])
        self.assertNotIn('hunter2', record['message'])
        self.assertNotIn('abc123def456ghi', record['message'])
        self.assertEqual(record['attributes'], {'api_key': observe.REDACTED, 'tokens_in': 12,
                                                'nested': {'access_token': observe.REDACTED}})

    def test_redaction_is_linear_and_leaves_words_alone(self):
        import time
        started = time.perf_counter()
        observe.redact('a-' * 20000 + ' ' + '-'.join(['word'] * 20000))
        self.assertLess(time.perf_counter() - started, 1)
        for text in ('Using Basic configuration defaults', 'a bearer responsibility'):
            self.assertEqual(observe.redact(text), text)
        self.assertNotIn('dXNlcjpwYXNz', observe.redact('Authorization: Basic dXNlcjpwYXNzd29yZA=='))

    def test_formatted_records_match_the_contract(self):
        schema = json.loads((CONTRACTS / 'observe-record-v1.schema.json').read_text(encoding='utf-8'))
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema, format_checker=FormatChecker())
        logger = logging.getLogger('miax.test.contract')
        with Capture('miax.test.contract', 'miax.trace') as capture:
            logger.info('plain')
            try:
                with observe.span('step', agent_id='a1', size=2):
                    raise ValueError('bad')
            except ValueError:
                pass
        fixtures = [json.loads(line) for line in
                    (CONTRACTS / 'fixtures' / 'observe-record-v1.jsonl').read_text(encoding='utf-8').splitlines()]
        for record in (*capture.records, *fixtures):
            with self.subTest(record=record):
                validator.validate(record)
        with self.assertRaises(Exception):
            validator.validate({**fixtures[0], 'level': 'loud'})


class TaskAndContentTests(unittest.IsolatedAsyncioTestCase):
    async def test_guarded_task_failure_is_recorded_and_cancellation_is_not(self):
        async def fail():
            raise RuntimeError('lost')

        with Capture() as capture:
            failing = observe.create_task(fail(), name='failing')
            cancelled = observe.create_task(asyncio.sleep(10), name='cancelled')
            await asyncio.sleep(0)
            cancelled.cancel()
            await asyncio.gather(failing, cancelled, return_exceptions=True)
        (record,) = capture.events('task.failed')
        self.assertEqual((record['attributes']['task'], record['error']['type']), ('failing', 'RuntimeError'))

    async def test_content_is_recorded_only_when_enabled_and_never_to_ordinary_records(self):
        with Capture('miax') as ordinary, Capture('miax.content') as content:
            observe.content('model.prompt', text='hidden')
            observe.enable_content(True)
            try:
                observe.content('model.prompt', text='shown')
            finally:
                observe.enable_content(False)
        self.assertEqual([record['attributes'] for record in content.records], [{'text': 'shown'}])
        self.assertEqual(ordinary.records, [])


class InstrumentationTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_and_tool_steps_nest_under_the_callers_agent_turn(self):
        tools = NativeTools('test.tools')

        @tools.tool('lookup', 'Look something up.')
        def lookup():
            return 'found'

        provider = Scripted({'main': [[ToolCall('c1', 'lookup', {})], ['Done.']]})
        engine = NeuralEngine({'test': ModelConnection('test', 'Test', 'controlled', provider)})
        runtime = AgentRuntime(engine, ContextService(InMemoryStore()), ProfileRegistry([profile('main', 'main')]),
                               tools=ToolEngine())
        runtime.tools.add_provider(tools)
        await runtime.open()
        self.addAsyncCleanup(runtime.close)
        with Capture() as capture:
            agent = await runtime.start('main', id='main')
            with observe.span('request', request_id='r1') as request:
                runtime.send('main', 'Look it up.', request_id='r1')
            await agent.idle()
        (turn,) = capture.events('agent.turn')
        self.assertEqual((turn['trace_id'], turn['parent_span_id']), (request.context.trace_id,
                                                                       request.context.span_id))
        self.assertEqual((turn['agent_id'], turn['request_id']), ('main', 'r1'))
        calls = capture.events('model.call')
        (tool,) = capture.events('tool.call')
        self.assertEqual(len(calls), 2)
        for step in (*calls, tool):
            self.assertEqual((step['trace_id'], step['parent_span_id']), (turn['trace_id'], turn['span_id']))
        self.assertEqual((tool['attributes']['tool'], tool['attributes']['provider']), ('lookup', 'test.tools'))
        self.assertEqual(calls[0]['attributes']['model'], 'main')
        self.assertIn('time_to_first_token_ms', calls[0]['attributes'])

    async def test_delegated_work_runs_in_a_linked_trace(self):
        provider = Scripted({'worker': [['Working.']], 'main': [['Noted.']]})
        engine = NeuralEngine({'test': ModelConnection('test', 'Test', 'controlled', provider)})
        runtime = AgentRuntime(engine, ContextService(InMemoryStore()),
                               ProfileRegistry([profile('main', 'main'), profile('worker', 'worker')]))
        await runtime.open()
        self.addAsyncCleanup(runtime.close)
        main = await runtime.start('main', id='main')
        with Capture() as capture:
            with observe.span('request') as request:
                child = await runtime.start('worker', id='child', parent_id=main.id, task='Do it.')
            await child.idle()
            await main.idle()
        turn = next(record for record in capture.events('agent.turn') if record['agent_id'] == 'child')
        self.assertNotEqual(turn['trace_id'], request.context.trace_id)
        self.assertEqual(turn['link_trace_id'], request.context.trace_id)
        report = next(record for record in capture.events('agent.turn') if record['agent_id'] == 'main')
        self.assertEqual(report['link_trace_id'], turn['trace_id'])

    async def test_a_failing_module_start_is_recorded_with_its_module(self):
        from miax.core import ContractRegistry, ModuleManager

        class Broken:
            id, version, provides, requires = 'broken', '1', (), ()

            async def start(self, context):
                raise RuntimeError('cannot start')

            async def stop(self):
                pass

        manager = ModuleManager(ContractRegistry())
        manager.add(Broken())
        with Capture() as capture, self.assertRaises(RuntimeError):
            await manager.start()
        (record,) = capture.events('module.start')
        self.assertEqual((record['module'], record['level'], record['error']['type']),
                         ('broken', 'error', 'RuntimeError'))


if __name__ == '__main__':
    unittest.main()
