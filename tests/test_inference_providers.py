import asyncio
from contextlib import aclosing
from decimal import Decimal
import json
import unittest

import httpx

from miax.neural.text.messages import Message, ToolCall, ToolSpec
from miax.neural import Capabilities, NeuralEngine, SettingCapability, TextGeneration
from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError
from miax.neural.providers.gemini import GeminiProvider
from miax.neural.providers.ollama import OllamaProvider
from miax.neural.providers.openai_compatible import OpenAICompatibleProvider
from miax.neural.providers.openrouter import OpenRouterProvider


CAPABILITIES = Capabilities(
    {'text.generate': 'supported'},
    {'temperature': SettingCapability('configurable'), 'seed': SettingCapability('fixed', 7),
     'top_k': SettingCapability('unsupported')},
    {'streaming': 'supported', 'tools': 'supported'})


def sse(*events, done=False):
    return ''.join('data: ' + json.dumps(event) + '\n\n' for event in events) + ('data: [DONE]\n\n' if done else '')


class InferenceProviderTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = NeuralEngine()
        self.addAsyncCleanup(self.engine.aclose)

    def submit(self, provider, *, model='m', stream=True, settings=None, tools=()):
        return self.engine.infer(TextGeneration(
            ModelConnection('connection', 'Fixture', 'test', provider), model, (Message('user', 'Hello'),),
            stream=stream, settings=settings or {}, tools=tools))

    async def test_compatible_receipt_retains_unknowns_and_does_not_claim_sent_settings_were_honored(self):
        bodies = []

        def handler(request):
            if request.url.path.endswith('/models'):
                return httpx.Response(200, json={'data': [{'id': 'm'}]})
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={
                'id': 'response-1', 'model': 'actual-revision',
                'choices': [{'message': {'role': 'assistant', 'content': 'Answer'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(client, 'https://fixture/v1', ('m',), model_capabilities={'m': CAPABILITIES})
            request = self.submit(provider, stream=False, settings={'temperature': 0.3, 'seed': 7})
            self.assertEqual((await request.result()).content, 'Answer')
            receipt = request.snapshot.receipt.inference
            self.assertEqual(receipt.requested_model, 'm')
            self.assertEqual(receipt.provider.model, 'actual-revision')
            self.assertEqual(receipt.provider.usage.total_tokens, 12)
            self.assertIsNone(receipt.provider.cost.amount)
            self.assertIsNone(receipt.provider.variant)
            self.assertIsNone(receipt.provider.provider)
            self.assertEqual(bodies[0]['temperature'], 0.3)
            self.assertNotIn('seed', bodies[0])
            settings = {setting.name: setting for setting in receipt.provider.settings}
            self.assertEqual(settings['temperature'].evidence, 'unconfirmed')
            self.assertIsNone(settings['temperature'].applied)
            self.assertEqual(settings['seed'].applied, 7)
            self.assertEqual(settings['seed'].evidence, 'fixed')
            for settings, code in [({'seed': 8}, 'setting_fixed'), ({'top_k': 3}, 'setting_unsupported'),
                                   ({'stop': ('x',)}, 'setting_unknown'), ({'temperature': -1}, 'invalid_setting')]:
                with self.subTest(settings=settings):
                    with self.assertRaises(ProviderError) as caught:
                        await self.submit(provider, settings=settings).result()
                    self.assertEqual(caught.exception.code, code)
            self.assertEqual(len(bodies), 1)

    async def test_openrouter_maps_discovery_and_preserves_terminal_usage_cost_and_routing(self):
        bodies = []

        def handler(request):
            if request.url.path.endswith('/models'):
                return httpx.Response(200, json={'data': [{
                    'id': 'm', 'hugging_face_id': 'publisher/model', 'canonical_slug': 'publisher/model-revision',
                    'architecture': {'output_modalities': ['text']}, 'supported_parameters': ['temperature', 'tools']}]})
            bodies.append(json.loads(request.content))
            return httpx.Response(200, text=sse(
                {'id': 'response', 'model': 'm', 'provider': 'actual-upstream',
                 'choices': [{'index': 0, 'delta': {'content': 'Hello'}}]},
                {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]},
                {'choices': [], 'usage': {'prompt_tokens': 4, 'completion_tokens': 1, 'cost': 0}},
                done=True))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenRouterProvider(client, models=('m',), api_key='synthetic-key', upstream_provider='upstream',
                                          quantization='fp16', data_collection='deny', zero_data_retention=True)
            discovered = await provider.discover()
            self.assertEqual(discovered[0].canonical_model, 'hf:publisher/model')
            self.assertEqual(discovered[0].capabilities.settings['temperature'].state, 'configurable')
            request = self.submit(provider, settings={'temperature': 0.5})
            self.assertEqual((await request.result()).content, 'Hello')
            receipt = request.snapshot.receipt.inference.provider
            self.assertEqual(receipt.provider, 'actual-upstream')
            self.assertEqual(receipt.usage.input_tokens, 4)
            self.assertIsNone(receipt.usage.total_tokens)
            self.assertEqual(receipt.cost.amount, Decimal(0))
            self.assertEqual(bodies[0]['provider'], {
                'allow_fallbacks': False, 'require_parameters': True, 'only': ['upstream'],
                'quantizations': ['fp16'], 'data_collection': 'deny', 'zdr': True})
            self.assertNotIn('synthetic-key', repr(provider))

    async def test_ollama_reports_usage_and_rejects_explicit_unsupported_tools(self):
        bodies = []
        supports_tools = False

        def handler(request):
            if request.url.path == '/api/tags':
                return httpx.Response(200, json={'models': [{'name': 'm', 'size': 1}]})
            if request.url.path == '/api/show':
                return httpx.Response(200, json={'capabilities': ['completion'] + (['tools'] if supports_tools else []),
                                                'details': {'quantization_level': 'Q4_K_M'}})
            bodies.append(json.loads(request.content))
            return httpx.Response(200, text=json.dumps({
                'model': 'm', 'message': {'role': 'assistant', 'content': 'Local'}, 'done': True,
                'done_reason': 'stop', 'prompt_eval_count': 3, 'eval_count': 2}) + '\n')

        async with httpx.AsyncClient(base_url='http://fixture', transport=httpx.MockTransport(handler)) as client:
            provider = OllamaProvider(client)
            self.assertEqual((await provider.discover())[0].variant, 'Q4_K_M')
            request = self.submit(provider, settings={'max_output_tokens': 20})
            self.assertEqual((await request.result()).content, 'Local')
            self.assertEqual(request.snapshot.receipt.inference.provider.usage.total_tokens, 5)
            self.assertIsNone(request.snapshot.receipt.inference.provider.cost.amount)
            self.assertEqual(bodies[0]['options'], {'num_predict': 20})
            with self.assertRaises(ProviderError) as caught:
                await self.submit(provider, tools=(ToolSpec('lookup', 'Look up'),)).result()
            self.assertEqual(caught.exception.code, 'capability_unsupported')
            self.assertEqual(len(bodies), 1)

    async def test_gemini_native_pagination_usage_and_function_signature_roundtrip(self):
        requests = []

        def handler(request):
            requests.append(request)
            self.assertEqual(request.headers['x-goog-api-key'], 'synthetic-key')
            self.assertNotIn('synthetic-key', str(request.url))
            if request.url.path.endswith('/models'):
                if request.url.params.get('pageToken'):
                    return httpx.Response(200, json={'models': [{'name': 'models/m', 'supportedGenerationMethods': ['generateContent']}]})
                return httpx.Response(200, json={'models': [], 'nextPageToken': 'page-2'})
            if request.method == 'GET':
                return httpx.Response(200, json={'supportedGenerationMethods': ['generateContent']})
            return httpx.Response(200, json={
                'modelVersion': 'm-001', 'responseId': 'response',
                'candidates': [{'content': {'role': 'model', 'parts': [{
                    'functionCall': {'name': 'lookup', 'args': {'id': 7}}, 'thoughtSignature': 'opaque-signature'}]},
                    'finishReason': 'STOP'}],
                'usageMetadata': {'promptTokenCount': 3, 'candidatesTokenCount': 2, 'totalTokenCount': 6, 'thoughtsTokenCount': 1}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = GeminiProvider(client, 'synthetic-key', ('m',), model_capabilities={'m': CAPABILITIES})
            self.assertEqual([model.id for model in await provider.discover()], ['m'])
            request = self.submit(provider, stream=False, tools=(ToolSpec('lookup', 'Lookup'),))
            reply = await request.result()
            call = reply.tool_calls[0]
            self.assertEqual(call.arguments, {'id': 7})
            self.assertEqual(call.provider_data['gemini_thought_signature'], 'opaque-signature')
            receipt = request.snapshot.receipt.inference.provider
            self.assertEqual((receipt.model, receipt.usage.reasoning_tokens, receipt.usage.total_tokens), ('m-001', 1, 6))
            history = (Message('system', 'Instructions'), Message('user', 'Hello'), reply,
                       Message('tool', 'Found', tool_call_id=call.id))
            body = provider._payload(history, (), {})
            self.assertEqual(body['systemInstruction']['parts'], [{'text': 'Instructions'}])
            self.assertEqual(body['contents'][1]['parts'][0]['thoughtSignature'], 'opaque-signature')
            self.assertEqual(body['contents'][2]['parts'][0]['functionResponse']['name'], 'lookup')
            parallel = ToolCall('parallel', 'second', {})
            parallel_body = provider._payload((
                Message('assistant', '', tool_calls=(call, parallel)),
                Message('tool', 'First', tool_call_id=call.id),
                Message('tool', 'Second', tool_call_id=parallel.id)), (), {})
            self.assertEqual(len(parallel_body['contents']), 2)
            self.assertEqual(len(parallel_body['contents'][1]['parts']), 2)
            self.assertNotIn('synthetic-key', repr(provider))
            self.assertTrue(requests[-1].url.path.endswith(':generateContent'))

    async def test_gemini_stream_and_failure_preserve_partial_output_and_receipt(self):
        generation_calls = []
        reason = 'STOP'

        def handler(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'supportedGenerationMethods': ['generateContent']})
            generation_calls.append(request)
            return httpx.Response(200, text=sse(
                {'modelVersion': 'm-001', 'candidates': [{'content': {'parts': [{'text': 'Partial'}]}}]},
                {'usageMetadata': {'promptTokenCount': 2}, 'candidates': [{'finishReason': reason}]}))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = GeminiProvider(client, 'synthetic-key', ('m',))
            request = self.submit(provider)
            self.assertEqual((await request.result()).content, 'Partial')
            self.assertEqual(request.snapshot.receipt.inference.provider.model, 'm-001')
            reason = 'MAX_TOKENS'
            failed = self.submit(provider)
            with self.assertRaises(ProviderError) as caught:
                await failed.result()
            self.assertEqual(caught.exception.code, 'response_incomplete')
            self.assertEqual(failed.snapshot.output.content, 'Partial')
            self.assertEqual(failed.snapshot.receipt.inference.provider.finish_reason, 'MAX_TOKENS')
            self.assertEqual(len(generation_calls), 2)

    async def test_gemini_cancellation_closes_response_without_closing_shared_client(self):
        gate = asyncio.Event()

        class Wire(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield sse({'candidates': [{'content': {'parts': [{'text': 'First'}]}}]}).encode()
                await gate.wait()

            async def aclose(self):
                self.closed = True

        wire = Wire()

        def handler(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'supportedGenerationMethods': ['generateContent']})
            return httpx.Response(200, stream=wire)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            request = self.submit(GeminiProvider(client, 'synthetic-key', ('m',)))
            async with aclosing(request.events()) as events:
                async for event in events:
                    if request.snapshot.output.content:
                        break
            await request.aclose()
            self.assertEqual(request.snapshot.status, 'cancelled')
            self.assertTrue(wire.closed)
            self.assertFalse(client.is_closed)

    async def test_new_provider_failures_are_safe_and_never_retried(self):
        for provider_type in (GeminiProvider, OpenRouterProvider):
            for status, code in ((401, 'provider_auth'), (429, 'provider_limit'), (500, 'provider_error')):
                with self.subTest(provider=provider_type.__name__, status=status):
                    calls = []

                    def handler(request):
                        calls.append(request)
                        return httpx.Response(status, text='synthetic-private-diagnostic')

                    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                        provider = (GeminiProvider(client, 'synthetic-key', ('m',)) if provider_type is GeminiProvider
                                    else OpenRouterProvider(client, models=('m',)))
                        with self.assertRaises(ProviderError) as caught:
                            await self.submit(provider).result()
                        self.assertEqual(caught.exception.code, code)
                        self.assertNotIn('synthetic-private-diagnostic', str(caught.exception))
                        self.assertEqual(len(calls), 1)

    async def test_gemini_does_not_forward_custom_api_key_through_redirects(self):
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(302, headers={'location': 'https://other.invalid/models/m'})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True) as client:
            with self.assertRaises(ProviderError) as caught:
                await self.submit(GeminiProvider(client, 'synthetic-key', ('m',))).result()
            self.assertEqual(caught.exception.code, 'provider_redirect')
            self.assertEqual(len(requests), 1)
