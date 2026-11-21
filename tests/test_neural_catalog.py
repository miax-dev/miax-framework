import tempfile
from pathlib import Path
import unittest

from miax.identity import IdentityError, IdentityRegistry
from miax.neural import (
    Capabilities, CatalogEntry, ModelCatalog, ModelReference, NeuralEngine,
    Offering, ProviderModel, ResolutionError, SettingCapability,
    TextGeneration,
)
from miax.neural.text.messages import Message
from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import ProviderReceipt


CAPABILITIES = Capabilities(
    {'text.generate': 'supported'}, {'temperature': SettingCapability('configurable')},
    {'streaming': 'supported', 'tools': 'unsupported'})


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'models.sqlite'
        self.catalog = ModelCatalog(self.path)
        self.addCleanup(self.catalog.close)
        for entry in (
            CatalogEntry('family', 'family', 'Example'),
            CatalogEntry('model', 'model', 'Exact model revision', 'family'),
            CatalogEntry('original', 'variant', 'Original', 'model', original=True),
            CatalogEntry('quantized', 'variant', 'Q4', 'model', original=False),
        ):
            self.catalog.put(entry)
        self.connections = {name: ModelConnection(name, name, 'test', object()) for name in ('a', 'b')}

    def offering(self, identifier, connection, variant='original', **kwargs):
        offering = Offering(identifier, variant, connection, 'provider-name', CAPABILITIES, **kwargs)
        self.catalog.put_offering(offering)
        return offering

    def resolve(self, reference, **kwargs):
        return self.catalog.resolve(reference, self.connections, operation='text.generate', **kwargs)

    def test_persistence_alias_edits_and_rekey_preserve_links(self):
        self.offering('offering', 'a')
        self.catalog.set_alias('original', 'provider:a', 'model:original')
        self.catalog.rekey('original', 'synced-variant')
        self.catalog.rekey_offering('offering', 'synced-offering')
        with ModelCatalog(self.path) as reopened:
            self.assertEqual(reopened.alias('provider:a', 'model:original').id, 'synced-variant')
            self.assertEqual(reopened.offerings()[0].variant_id, 'synced-variant')
            self.assertEqual(reopened.offerings()[0].id, 'synced-offering')
            self.assertEqual(reopened.offerings()[0].capabilities, CAPABILITIES)
        self.catalog.set_alias('quantized', 'provider:a', 'model:original')
        self.assertEqual(self.catalog.alias('provider:a', 'model:original').id, 'quantized')
        with self.assertRaises(ValueError):
            self.catalog.rekey_offering('synced-offering', 'model')
        with self.assertRaises(ValueError):
            self.catalog.rekey('model', 'synced-offering')

    def test_provider_order_never_relaxes_variant_or_other_requirements(self):
        self.offering('a-offer', 'a', available=False)
        self.offering('b-offer', 'b', properties={'local': True})
        selected = self.resolve(ModelReference('model', ('a', 'b'), {'local': True}))
        self.assertEqual((selected.model.id, selected.variant.id, selected.connection.id), ('model', 'original', 'b'))
        self.assertEqual(selected.rejections[0].criterion, 'availability')
        for reference in (ModelReference('model', ('a',)), ModelReference('model', ('b',), {'local': False})):
            with self.assertRaises(ResolutionError) as caught:
                self.resolve(reference)
            self.assertTrue(caught.exception.rejections)
            self.assertIn('Cannot resolve', str(caught.exception))
        self.catalog.put_offering(Offering('b-offer', 'original', 'b', 'provider-name', CAPABILITIES, False))
        self.offering('a-quantized', 'a', 'quantized')
        with self.assertRaises(ResolutionError):
            self.resolve(ModelReference('model', ('a', 'b')))
        self.assertEqual(self.resolve(ModelReference('quantized', ('a',))).variant.id, 'quantized')

    def test_unknown_original_and_unsupported_settings_fail_without_substitution(self):
        self.catalog.put(CatalogEntry('original', 'variant', 'Unknown', 'model', original=None))
        self.offering('a-offer', 'a')
        with self.assertRaises(ResolutionError) as caught:
            self.resolve(ModelReference('model'))
        self.assertEqual(caught.exception.rejections[0].criterion, 'variant')
        with self.assertRaises(ResolutionError) as caught:
            self.resolve(ModelReference('original'), settings={'seed': 1})
        self.assertEqual(caught.exception.rejections[0].criterion, 'setting_unknown')
        with self.assertRaises(ResolutionError):
            self.resolve(ModelReference('original'), features=('tools',))

    def test_discovery_is_conservative_stable_and_transactional(self):
        model = ProviderModel('same-name', CAPABILITIES, canonical_model='publisher:exact-model', variant='Q4')
        first = self.catalog.refresh('a', (model,))[0]
        second = self.catalog.refresh('a', (model,))[0]
        other = self.catalog.refresh('b', (model,))[0]
        self.assertEqual(first.id, second.id)
        self.assertEqual(first.variant_id, second.variant_id)
        self.assertNotEqual(first.variant_id, other.variant_id)
        self.assertEqual(self.catalog.get(first.variant_id).parent_id, self.catalog.get(other.variant_id).parent_id)
        self.catalog.refresh('unrelated', (ProviderModel('same-name', CAPABILITIES),))
        self.assertEqual(len([entry for entry in self.catalog.entries('model') if entry.name == 'same-name']), 2)
        with self.assertRaises(ValueError):
            self.catalog.refresh('a', (ProviderModel('new', CAPABILITIES), ProviderModel('', CAPABILITIES)))
        self.assertTrue(self.catalog.offerings('a')[0].available)
        self.assertEqual(len(self.catalog.offerings('a')), 1)
        self.catalog.refresh('a', ())
        self.assertFalse(self.catalog.offerings('a')[0].available)
        self.assertTrue(self.catalog.offerings('b')[0].available)

    def test_changed_discovery_identity_retires_offering_instead_of_retargeting_its_id(self):
        first = self.catalog.refresh('a', (ProviderModel('alias', CAPABILITIES, variant='Q4'),))[0]
        self.catalog.refresh('a', (ProviderModel('alias', CAPABILITIES, variant='Q8'),))
        offerings = self.catalog.offerings('a')
        self.assertEqual(len(offerings), 2)
        old = next(offering for offering in offerings if offering.id == first.id)
        self.assertFalse(old.available)
        self.assertEqual(old.variant_id, first.variant_id)
        self.assertNotEqual(next(offering for offering in offerings if offering.available).variant_id, first.variant_id)
        with self.assertRaises(ResolutionError):
            self.resolve(ModelReference(first.id))


class EngineSelectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_resolved_request_preserves_selection_evidence_and_never_retries_generation(self):
        calls = []

        class Provider:
            def __init__(self, name):
                self.name = name

            async def discover(self):
                return (ProviderModel('m', CAPABILITIES),)

            async def capabilities(self, model):
                return CAPABILITIES

            async def generate(self, *args, **kwargs):
                calls.append(self.name)
                yield ProviderReceipt(model='m-revision', provider=self.name)
                yield 'Partial'
                raise ProviderError('provider_unavailable', 'Connection interrupted.')

        with ModelCatalog(':memory:') as catalog:
            for entry in (CatalogEntry('f', 'family', 'f'), CatalogEntry('m', 'model', 'm', 'f'),
                          CatalogEntry('v', 'variant', 'original', 'm', original=True)):
                catalog.put(entry)
            for name in ('a', 'b'):
                catalog.put_offering(Offering(name, 'v', name, 'm', CAPABILITIES, properties={'local': True}))
            engine = NeuralEngine({name: ModelConnection(name, name, 'test', Provider(name)) for name in ('a', 'b')},
                                  catalog=catalog)
            self.addAsyncCleanup(engine.aclose)
            reference = ModelReference('m', ('a', 'b'), {'local': True})
            selected = await engine.resolve(reference, settings={'temperature': 0.5}, features=('streaming',))
            request = engine.infer(TextGeneration.from_selection(
                selected, (Message('user', 'Hello'),), settings={'temperature': 0.5}))
            with self.assertRaises(ProviderError) as caught:
                await request.result()
            self.assertEqual(caught.exception.code, 'provider_unavailable')
            self.assertEqual(calls, ['a'])
            self.assertEqual(request.snapshot.output.content, 'Partial')
            receipt = request.snapshot.receipt.inference
            self.assertEqual((receipt.requested_reference, receipt.model_id, receipt.variant_id), ('m', 'm', 'v'))
            self.assertEqual(receipt.allowed_providers, ('a', 'b'))
            self.assertEqual(receipt.requirements, (('local', True),))
            self.assertEqual(receipt.provider.model, 'm-revision')
            self.assertEqual(receipt.provider.settings[0].requested, 0.5)
            self.assertIsNone(receipt.provider.settings[0].applied)

    async def test_preflight_rejects_changed_identity_without_retargeting_exact_offering(self):
        class Provider:
            variant = 'Q4'

            async def discover(self):
                return (ProviderModel('m', CAPABILITIES, variant=self.variant),)

            async def capabilities(self, model):
                return CAPABILITIES

            async def generate(self, *args, **kwargs):
                raise AssertionError('Preflight must not generate.')
                yield ''

        provider = Provider()
        with ModelCatalog(':memory:') as catalog:
            offering = catalog.refresh('a', await provider.discover())[0]
            engine = NeuralEngine({'a': ModelConnection('a', 'a', 'test', provider)}, catalog=catalog)
            self.addAsyncCleanup(engine.aclose)
            selected = await engine.resolve(ModelReference(offering.id))
            self.assertEqual(selected.offering.id, offering.id)
            provider.variant = 'Q8'
            with self.assertRaises(ResolutionError) as caught:
                await engine.resolve(ModelReference(offering.id))
            self.assertEqual(caught.exception.rejections[0].criterion, 'identity_changed')

    async def test_preflight_switches_only_before_submission_with_explicit_allowed_providers(self):
        calls = []

        class Provider:
            def __init__(self, name):
                self.name = name

            async def discover(self):
                return (ProviderModel('m', CAPABILITIES),)

            async def capabilities(self, model):
                calls.append(self.name)
                if self.name == 'a':
                    raise ProviderError('provider_unavailable', 'Provider is offline.')
                return CAPABILITIES

            async def generate(self, *args, **kwargs):
                raise AssertionError('Resolution must never generate.')
                yield ''

        with ModelCatalog(':memory:') as catalog:
            for entry in (CatalogEntry('f', 'family', 'f'), CatalogEntry('m', 'model', 'm', 'f'),
                          CatalogEntry('v', 'variant', 'original', 'm', original=True)):
                catalog.put(entry)
            for name in ('a', 'b'):
                catalog.put_offering(Offering(name, 'v', name, 'm', CAPABILITIES))
            connections = {name: ModelConnection(name, name, 'test', Provider(name)) for name in ('a', 'b')}
            engine = NeuralEngine(connections, catalog=catalog)
            self.addAsyncCleanup(engine.aclose)
            selected = await engine.resolve(ModelReference('m', ('a', 'b')))
            self.assertEqual(selected.connection.id, 'b')
            self.assertEqual(selected.rejections[0].criterion, 'provider_unavailable')
            self.assertEqual(calls, ['a', 'b'])
            with self.assertRaises(ResolutionError):
                await engine.resolve(ModelReference('m', ('a',)))
            self.assertEqual(calls, ['a', 'b', 'a'])
            async def denied(model):
                raise ProviderError('provider_auth', 'Authentication failed.')
            connections['a'].provider.capabilities = denied
            with self.assertRaises(ProviderError) as caught:
                await engine.resolve(ModelReference('m', ('a', 'b')))
            self.assertEqual(caught.exception.code, 'provider_auth')
            self.assertEqual(calls, ['a', 'b', 'a'])

    async def test_discovery_isolates_safe_failures_and_does_not_invalidate_previous_snapshot(self):
        class Provider:
            async def discover(self):
                raise ProviderError('provider_auth', 'Authentication failed.')

            async def capabilities(self, model):
                return CAPABILITIES

            async def generate(self, *args, **kwargs):
                yield ''

        with ModelCatalog(':memory:') as catalog:
            original = catalog.refresh('a', (ProviderModel('m', CAPABILITIES),))[0]
            engine = NeuralEngine({'a': ModelConnection('a', 'a', 'test', Provider())}, catalog=catalog)
            self.addAsyncCleanup(engine.aclose)
            results = await engine.discover(('a', 'missing'))
            self.assertEqual([result.error.code for result in results], ['provider_auth', 'connection_not_available'])
            self.assertEqual(catalog.offerings('a')[0], original)


class DurableCatalogIdentityTests(unittest.TestCase):
    def test_discovered_rows_resolve_after_restart_and_weight_evidence_stays_separate(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        with IdentityRegistry(root / 'identities.sqlite') as identities:
            with ModelCatalog(root / 'models.sqlite', identities) as catalog:
                offering = catalog.refresh('a', (ProviderModel('m', CAPABILITIES, family='Family'),))[0]
                record = identities.resolve(offering.id)
                self.assertEqual((record.type_id, record.issuer, record.state),
                                 ('miax.neural.catalog/1', identities.root, 'active'))
                self.assertIsNone(catalog.get(offering.variant_id).identity)
                with self.assertRaises(IdentityError):
                    identities.resolve(offering.discovery_identity)
                row_id = offering.id
        with IdentityRegistry(root / 'identities.sqlite') as identities:
            with ModelCatalog(root / 'models.sqlite', identities) as catalog:
                self.assertEqual(catalog.offerings()[0].id, row_id)
                self.assertEqual(identities.resolve(row_id).state, 'active')
