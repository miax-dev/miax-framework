import asyncio
from decimal import Decimal
import json
import unittest

import httpx

from miax.neural import (
    Capabilities, ModelCatalog, ModelReference, NeuralEngine, ProviderModel,
    ProviderReceipt, SettingCapability, TextGeneration,
)
from miax.neural.vectors.contracts import EmbeddingVector, RankedDocument
from miax.neural.vectors.operations import Reranking, TextEmbedding
from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError
from miax.neural.providers.gemini import GeminiProvider
from miax.neural.providers.ollama import OllamaProvider
from miax.neural.providers.openai_compatible import OpenAICompatibleProvider
from miax.neural.providers.openrouter import OpenRouterProvider


EMBED = Capabilities({'text.embed': 'supported'}, {'dimensions': SettingCapability('configurable')})
RERANK = Capabilities({'text.rerank': 'supported'}, {'top_n': SettingCapability('configurable')})


class VectorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = NeuralEngine()
        self.addAsyncCleanup(self.engine.aclose)

    def connection(self, provider):
        return ModelConnection('c', 'Fixture', 'test', provider)

    async def test_vector_operations_accept_declared_provider_settings_only(self):
        received = []
        vector, rank = EmbeddingVector(0, (1.0,)), RankedDocument(0, 0.9)

        class Provider:
            async def discover(self):
                return ()

            async def capabilities(self, model):
                return Capabilities({'text.embed': 'supported', 'text.rerank': 'supported'},
                                    {'task': SettingCapability('configurable')})

            async def embed(self, inputs, *, model, settings):
                received.append(settings)
                yield vector

            async def rerank(self, query, documents, *, model, settings):
                received.append(settings)
                yield rank

        connection = self.connection(Provider())
        for operation, inputs, expected in (
            (TextEmbedding, (('text',),), vector),
            (Reranking, ('query', ('text',)), rank),
        ):
            request = self.engine.infer(operation(connection, 'm', *inputs, settings={'task': 'search'}))
            self.assertEqual(await request.result(), (expected,))
            with self.assertRaises(ProviderError) as caught:
                await self.engine.infer(operation(connection, 'm', *inputs, settings={'undeclared': True})).result()
            self.assertEqual(caught.exception.code, 'setting_unknown')
        self.assertEqual(received, [{'task': 'search'}] * 2)

    async def test_ollama_embedding_only_discovery_capture_and_local_guard(self):
        posts = []
        remote = False

        def handler(request):
            if request.url.path == '/api/tags':
                return httpx.Response(200, json={'models': [
                    {'name': 'm', 'size': 1, 'capabilities': ['embedding']}]})
            if request.url.path == '/api/show':
                return httpx.Response(200, json={'capabilities': ['embedding'], 'remote_host': 'cloud' if remote else ''})
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={'model': 'm', 'embeddings': [[1, 2], [3, 4]], 'prompt_eval_count': 7})

        async with httpx.AsyncClient(base_url='http://fixture', transport=httpx.MockTransport(handler)) as client:
            provider = OllamaProvider(client)
            self.assertEqual((await provider.discover())[0].capabilities.operations['text.embed'], 'supported')
            inputs, settings = ['first', 'second'], {'dimensions': 2}
            request = self.engine.infer(TextEmbedding(self.connection(provider), 'm', inputs, settings))
            inputs[0], settings['dimensions'] = 'changed', 99
            self.assertEqual([v.values for v in await request.result()], [(1, 2), (3, 4)])
            self.assertEqual(posts, [{'model': 'm', 'input': ['first', 'second'], 'truncate': False, 'dimensions': 2}])
            self.assertEqual(request.snapshot.receipt.inference.provider.usage.input_tokens, 7)
            self.assertIsNone(request.snapshot.receipt.inference.provider.cost.amount)
            remote = True
            with self.assertRaises(ProviderError) as caught:
                await self.engine.infer(TextEmbedding(self.connection(provider), 'm', ('x',))).result()
            self.assertEqual(caught.exception.code, 'model_not_available')
            self.assertEqual(len(posts), 1)

    async def test_compatible_embeddings_reorder_and_reject_malformed_batches(self):
        entries = [{'index': 1, 'embedding': [3, 4]}, {'index': 0, 'embedding': [1, 2]}]
        posts = []

        def handler(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'data': [{'id': 'm'}]})
            posts.append(json.loads(request.content))
            return httpx.Response(200, text=json.dumps({'model': 'revision', 'data': entries, 'usage': {'prompt_tokens': 2}}))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(client, 'https://fixture/v1', ('m',), model_capabilities={'m': EMBED})
            connection = self.connection(provider)
            request = self.engine.infer(TextEmbedding(connection, 'm', ('a', 'b'), {'dimensions': 2}))
            self.assertEqual([v.index for v in await request.result()], [0, 1])
            self.assertEqual(request.snapshot.receipt.inference.provider.model, 'revision')
            self.assertEqual(posts[0]['encoding_format'], 'float')
            for bad in (
                [{'index': 0, 'embedding': [1]}, {'index': 0, 'embedding': [2]}],
                [{'index': 0, 'embedding': [1]}, {'index': 1, 'embedding': [2, 3]}],
                [{'index': 0, 'embedding': [True]}, {'index': 1, 'embedding': [2]}],
                [{'index': 0, 'embedding': [float('nan')]}, {'index': 1, 'embedding': [2]}],
                [{'index': 0, 'embedding': [1]}],
            ):
                entries = bad
                with self.assertRaises(ProviderError) as caught:
                    await self.engine.infer(TextEmbedding(connection, 'm', ('a', 'b'))).result()
                self.assertEqual(caught.exception.code, 'invalid_response')
            unconfigured = OpenAICompatibleProvider(client, 'https://fixture/v1', ('m',))
            before = len(posts)
            with self.assertRaises(ProviderError) as caught:
                await self.engine.infer(TextEmbedding(self.connection(unconfigured), 'm', ('a',))).result()
            self.assertEqual(caught.exception.code, 'capability_unknown')
            self.assertEqual(len(posts), before)
            entries = [{'index': 0, 'embedding': [1, 2]}]
            fixed = OpenAICompatibleProvider(client, 'https://fixture/v1', ('m',), model_capabilities={
                'm': Capabilities({'text.embed': 'supported'}, {'dimensions': SettingCapability('fixed', 2)})})
            request = self.engine.infer(TextEmbedding(self.connection(fixed), 'm', ('a',), {'dimensions': 2}))
            await request.result()
            self.assertNotIn('dimensions', posts[-1])
            setting = request.snapshot.receipt.inference.provider.settings[0]
            self.assertEqual((setting.requested, setting.applied, setting.evidence), (2, 2, 'fixed'))

    async def test_native_reranking_requires_real_scores_and_preserves_input_indexes(self):
        results = [{'index': 1, 'relevance_score': 0.9}, {'index': 0, 'relevance_score': -0.5}]
        posts = []

        def handler(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'data': [{'id': 'm'}]})
            self.assertEqual(request.url.path, '/v1/rerank')
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={'id': 'ranking', 'results': results, 'usage': {'total_tokens': 6}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(client, 'https://fixture/v1', ('m',), model_capabilities={'m': RERANK})
            request = self.engine.infer(Reranking(self.connection(provider), 'm', 'query', ('a', 'b')))
            self.assertEqual(await request.result(), (RankedDocument(1, .9), RankedDocument(0, -.5)))
            self.assertEqual(posts[0], {'model': 'm', 'query': 'query', 'documents': ['a', 'b']})
            self.assertEqual(request.snapshot.receipt.inference.provider.request_id, 'ranking')
            for bad in (
                [{'index': 0, 'relevance_score': .1}, {'index': 1, 'relevance_score': .9}],
                [{'index': 0, 'relevance_score': .9}, {'index': 0, 'relevance_score': .1}],
                [{'index': 2, 'relevance_score': .9}],
            ):
                results = bad
                with self.assertRaises(ProviderError) as caught:
                    await self.engine.infer(Reranking(self.connection(provider), 'm', 'q', ('a', 'b'))).result()
                self.assertEqual(caught.exception.code, 'invalid_response')
            results = [{'index': 1, 'relevance_score': .9}]
            limited = self.engine.infer(Reranking(self.connection(provider), 'm', 'q', ('a', 'b'), {'top_n': 1}))
            self.assertEqual(await limited.result(), (RankedDocument(1, .9),))
            self.assertEqual(posts[-1]['top_n'], 1)

    async def test_gemini_batch_embeddings_use_native_transport_without_claiming_missing_usage(self):
        posts = []

        def handler(request):
            self.assertEqual(request.headers['x-goog-api-key'], 'synthetic-key')
            if request.method == 'GET':
                return httpx.Response(200, json={'supportedGenerationMethods': ['embedContent']})
            posts.append(json.loads(request.content))
            self.assertTrue(request.url.path.endswith('/m:batchEmbedContents'))
            return httpx.Response(200, json={'embeddings': [{'values': [1, 0]}, {'values': [0, 1]}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            request = self.engine.infer(TextEmbedding(
                self.connection(GeminiProvider(client, 'synthetic-key', ('m',))), 'm', ('a', 'b'), {'dimensions': 2}))
            self.assertEqual(len(await request.result()), 2)
            self.assertEqual(posts[0]['requests'][0], {
                'model': 'models/m', 'content': {'parts': [{'text': 'a'}]}, 'outputDimensionality': 2})
            self.assertIsNone(request.snapshot.receipt.inference.provider.usage.input_tokens)
            self.assertIsNone(request.snapshot.receipt.inference.provider.model)

    async def test_openrouter_embedding_catalog_and_routing_accounting(self):
        posts = []

        def handler(request):
            if request.url.path.endswith('/embeddings/models'):
                return httpx.Response(200, json={'data': [{'id': 'm'}]})
            if request.method == 'GET':
                return httpx.Response(200, json={'data': []})
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={'data': [{'index': 0, 'embedding': [1, 2]}],
                                             'usage': {'cost': .01, 'prompt_tokens': 3}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenRouterProvider(client, embedding_models=('m',), upstream_provider='upstream')
            discovered = await provider.discover()
            self.assertEqual(discovered[0].capabilities.operations['text.generate'], 'unsupported')
            request = self.engine.infer(TextEmbedding(self.connection(provider), 'm', ('a',)))
            self.assertEqual(len(await request.result()), 1)
            self.assertFalse(posts[0]['provider']['allow_fallbacks'])
            self.assertTrue(posts[0]['provider']['require_parameters'])
            self.assertEqual(posts[0]['provider']['only'], ['upstream'])
            self.assertEqual(request.snapshot.receipt.inference.provider.cost.amount, Decimal('.01'))

    async def test_non_chat_provider_catalog_selection_and_cancellation_close_its_iterator(self):
        started, closed = asyncio.Event(), asyncio.Event()

        class EmbeddingsOnly:
            async def discover(self):
                return (ProviderModel('m', EMBED),)

            async def capabilities(self, model):
                return EMBED

            async def embed(self, inputs, *, model, settings):
                try:
                    yield ProviderReceipt(request_id='vector-request')
                    started.set()
                    await asyncio.Event().wait()
                    yield EmbeddingVector(0, (1,))
                finally:
                    closed.set()

        connection = self.connection(EmbeddingsOnly())
        with ModelCatalog(':memory:') as catalog:
            engine = NeuralEngine({'c': connection}, catalog=catalog)
            self.addAsyncCleanup(engine.aclose)
            offered = (await engine.discover())[0].offerings[0]
            selected = await engine.resolve(ModelReference(offered.id), operation='text.embed')
            request = engine.infer(TextEmbedding.from_selection(selected, ('a',)))
            await started.wait()
            await request.aclose()
            self.assertTrue(closed.is_set())
            self.assertEqual(request.snapshot.status, 'cancelled')
            self.assertEqual(request.snapshot.receipt.inference.offering_id, offered.id)
            self.assertEqual(request.snapshot.receipt.inference.provider.request_id, 'vector-request')
            with self.assertRaises(ProviderError) as caught:
                await self.engine.infer(TextGeneration(connection, 'm', (), stream=False)).result()
            self.assertEqual(caught.exception.code, 'capability_unsupported')

    async def test_requested_dimensions_are_not_silently_ignored(self):
        def handler(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'data': [{'id': 'm'}]})
            return httpx.Response(200, json={'data': [{'index': 0, 'embedding': [1]}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(client, 'https://fixture', ('m',), model_capabilities={'m': EMBED})
            with self.assertRaises(ProviderError) as caught:
                await self.engine.infer(TextEmbedding(self.connection(provider), 'm', ('a',), {'dimensions': 2})).result()
            self.assertEqual(caught.exception.code, 'invalid_response')
