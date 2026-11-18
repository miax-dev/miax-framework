import asyncio
from dataclasses import replace
from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from miax.neural import (
    Capabilities, CatalogEntry, ModelCatalog, ModelReference, NeuralEngine,
    Offering, ProviderModel, ResolutionError,
)
from miax.neural.catalog.matching import ModelMatcher
from miax.neural.catalog.match_records import MatchAssessment, MatchEvidence
from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import ProviderReceipt


CAPABILITIES = Capabilities({'text.generate': 'supported'})
EVIDENCE = MatchEvidence('https://publisher.example/model-card', 'Both names refer to revision abc123.',
                         datetime(2026, 11, 18, tzinfo=UTC))
ASSESSMENT = MatchAssessment('same', 'The publisher identifies the same revision.', (EVIDENCE,))


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'models.sqlite'
        self.catalog = ModelCatalog(self.path)
        self.addCleanup(self.catalog.close)
        self.catalog.put(CatalogEntry('f', 'family', 'Family'))
        for name in ('a', 'b', 'c'):
            self.catalog.put(CatalogEntry(name, 'model', name, 'f', identity=f'publisher:{name}'))
            self.catalog.put(CatalogEntry(f'{name}-v', 'variant', 'Original', name, original=True))
            self.catalog.put_offering(Offering(f'{name}-o', f'{name}-v', name, name, CAPABILITIES))
            self.catalog.set_alias(f'{name}-v', f'provider:{name}', name)

    def propose(self, source='a', target='b', assessment=ASSESSMENT):
        return self.catalog.propose_match(self.catalog.match_context(source, target), assessment)

    def test_explicit_approval_persists_without_rewriting_ids_and_can_be_revoked(self):
        proposal = self.propose()
        before = self.catalog.offerings()
        self.assertEqual(self.catalog.canonical_model('a').id, 'a')
        self.assertEqual(proposal.state, 'pending')
        self.catalog.review_match(proposal.id, 'accept')
        self.assertEqual(self.catalog.canonical_model('a').id, 'b')
        self.assertEqual(self.catalog.get('a-v').parent_id, 'a')
        self.assertEqual(self.catalog.alias('provider:a', 'a').id, 'a-v')
        self.assertEqual(self.catalog.offerings(), before)
        self.catalog.rekey('b', 'synced-b')
        with ModelCatalog(self.path) as reopened:
            saved = reopened.get_match(proposal.id)
            self.assertEqual(saved.assessment, ASSESSMENT)
            self.assertEqual(saved.context.target_model_id, 'synced-b')
            self.assertEqual(reopened.canonical_model('a').id, 'synced-b')
            self.assertEqual(saved.state, 'accepted')
            self.assertIsNotNone(saved.reviewed_at)
            reopened.review_match(proposal.id, 'revoke')
        self.assertEqual(self.catalog.canonical_model('a').id, 'a')
        self.assertEqual(self.catalog.matches()[0].state, 'revoked')

    def test_stale_and_nonpositive_claims_cannot_change_identity(self):
        proposal = self.propose()
        self.catalog.put(replace(self.catalog.get('a-v'), name='Changed revision metadata'))
        with self.assertRaises(ProviderError) as caught:
            self.catalog.review_match(proposal.id, 'accept')
        self.assertEqual(caught.exception.code, 'match_stale')
        self.assertEqual(self.catalog.get_match(proposal.id).state, 'pending')
        self.catalog.review_match(proposal.id, 'reject')
        for verdict in ('different', 'uncertain'):
            with self.subTest(verdict=verdict):
                assessment = MatchAssessment(verdict, 'Insufficient or contradictory evidence.',
                                             (EVIDENCE,) if verdict == 'different' else ())
                other = self.propose(assessment=assessment)
                with self.assertRaises(ProviderError) as caught:
                    self.catalog.review_match(other.id, 'accept')
                self.assertEqual(caught.exception.code, 'match_conflict')
                self.assertEqual(self.catalog.canonical_model('a').id, 'a')
        with self.assertRaises(ValueError):
            self.catalog.match_context('a-v', 'b')

    def test_approval_never_establishes_variant_equality_or_silently_selects_an_original(self):
        proposal = self.propose()
        self.catalog.review_match(proposal.id, 'accept')
        connections = {name: ModelConnection(name, name, 'test', object()) for name in ('a', 'b')}
        for identifier in ('a', 'b'):
            with self.assertRaises(ResolutionError):
                self.catalog.resolve(ModelReference(identifier), connections, operation='text.generate')
        selected = self.catalog.resolve(ModelReference('a-v'), connections, operation='text.generate')
        self.assertEqual((selected.model.id, selected.variant.id, selected.offering.id), ('b', 'a-v', 'a-o'))
        with self.assertRaises(ResolutionError):
            self.catalog.resolve(ModelReference('a-v', ('b',)), connections, operation='text.generate')
        self.catalog.refresh('new', (ProviderModel('alias', CAPABILITIES, canonical_model='publisher:a'),))
        new = self.catalog.offerings('new')[0]
        self.assertEqual(self.catalog.get(new.variant_id).parent_id, 'a')
        self.assertEqual(self.catalog.canonical_model(self.catalog.get(new.variant_id).parent_id).id, 'b')
        self.assertNotEqual(new.variant_id, 'a-v')
        self.assertNotEqual(new.variant_id, 'b-v')
        with self.assertRaises(ProviderError):
            self.catalog.match_context('b', 'a')
        self.catalog.review_match(proposal.id, 'revoke')
        self.assertEqual(self.catalog.canonical_model(self.catalog.get(new.variant_id).parent_id).id, 'a')

    def test_version_one_catalog_upgrades_without_losing_existing_identity(self):
        legacy_path = Path(self.directory.name) / 'legacy.sqlite'
        with sqlite3.connect(legacy_path) as legacy:
            legacy.executescript('''
                CREATE TABLE entries (id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL,
                    parent_id TEXT REFERENCES entries(id) ON UPDATE CASCADE, identity TEXT,
                    original INTEGER, UNIQUE(kind, parent_id, identity));
                CREATE TABLE offerings (id TEXT PRIMARY KEY,
                    variant_id TEXT NOT NULL REFERENCES entries(id) ON UPDATE CASCADE,
                    connection_id TEXT NOT NULL, provider_model TEXT NOT NULL, capabilities TEXT NOT NULL,
                    available INTEGER NOT NULL, observed_at TEXT, properties TEXT NOT NULL, discovery_identity TEXT);
                CREATE TABLE aliases (namespace TEXT NOT NULL, value TEXT NOT NULL,
                    entry_id TEXT NOT NULL REFERENCES entries(id) ON UPDATE CASCADE, PRIMARY KEY(namespace,value));
                INSERT INTO entries VALUES ('f','family','Family',NULL,NULL,NULL);
                INSERT INTO entries VALUES ('a','model','First','f',NULL,NULL);
                INSERT INTO entries VALUES ('b','model','Second','f',NULL,NULL);
                PRAGMA user_version=1;
            ''')
        with ModelCatalog(legacy_path) as upgraded:
            self.assertEqual(upgraded.get('a').name, 'First')
            proposal = upgraded.propose_match(upgraded.match_context('a', 'b'), ASSESSMENT)
            upgraded.review_match(proposal.id, 'accept')
            self.assertEqual(upgraded.canonical_model('a').id, 'b')


class MatcherInferenceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.catalog = ModelCatalog(':memory:')
        self.addCleanup(self.catalog.close)
        self.catalog.put(CatalogEntry('f', 'family', 'Family'))
        for name in ('a', 'b'):
            self.catalog.put(CatalogEntry(name, 'model', name, 'f'))
        self.engine = NeuralEngine()
        self.addAsyncCleanup(self.engine.aclose)

    def matcher(self, provider):
        return ModelMatcher(self.engine, ModelConnection('research', 'Research', 'test', provider), 'judge')

    async def test_inference_retains_citations_and_provenance_but_never_applies_a_match(self):
        captured = []

        class Provider:
            async def discover(self):
                return ()

            async def capabilities(self, model):
                return CAPABILITIES

            async def generate(self, messages, **kwargs):
                captured.append(json.loads(messages[-1].content))
                yield ProviderReceipt(model='judge-revision')
                yield '{"verdict":"same","reason":"Publisher confirms revision.","evidence":[0]}'

        proposal = await self.matcher(Provider()).propose(self.catalog, 'a', 'b', evidence=(EVIDENCE,))
        self.assertEqual(proposal.state, 'pending')
        self.assertEqual(proposal.assessment.evidence, (EVIDENCE,))
        self.assertEqual(proposal.assessment.reported_model, 'judge-revision')
        self.assertEqual(proposal.assessment.requested_model, 'judge')
        self.assertTrue(proposal.assessment.inference_request_id)
        self.assertEqual(captured[0]['sources'][0]['source'], EVIDENCE.source)
        self.assertEqual(self.catalog.canonical_model('a').id, 'a')

    async def test_bad_citations_or_claims_fail_without_persisting_or_retrying(self):
        calls = []

        class Provider:
            async def discover(self):
                return ()

            async def capabilities(self, model):
                return CAPABILITIES

            async def generate(self, messages, **kwargs):
                calls.append(kwargs['model'])
                yield self.response

        provider = Provider()
        for response in (
            'not JSON',
            '{"verdict":"same","reason":"Looks alike.","evidence":[]}',
            '{"verdict":"same","reason":"Invented source.","evidence":[5]}',
            '{"verdict":["same"],"reason":"Invalid verdict.","evidence":[0]}',
        ):
            with self.subTest(response=response):
                provider.response = response
                with self.assertRaises(ProviderError) as caught:
                    await self.matcher(provider).propose(self.catalog, 'a', 'b', evidence=(EVIDENCE,))
                self.assertEqual(caught.exception.code, 'invalid_match_response')
        self.assertEqual(len(calls), 4)
        self.assertEqual(self.catalog.matches(), ())

    async def test_cancelled_or_stale_inference_does_not_leave_a_proposal_or_owned_request(self):
        started, closed = asyncio.Event(), asyncio.Event()

        class Provider:
            async def discover(self):
                return ()

            async def capabilities(self, model):
                return CAPABILITIES

            async def generate(self, messages, **kwargs):
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()
                yield ''

        task = asyncio.create_task(self.matcher(Provider()).propose(self.catalog, 'a', 'b'))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())
        self.assertEqual(self.catalog.matches(), ())

        catalog = self.catalog

        class ChangedProvider:
            async def discover(self):
                return ()

            async def capabilities(self, model):
                return CAPABILITIES

            async def generate(self, messages, **kwargs):
                catalog.put(replace(catalog.get('a'), name='Changed during inference'))
                yield '{"verdict":"same","reason":"Publisher confirms revision.","evidence":[0]}'

        with self.assertRaises(ProviderError) as caught:
            await self.matcher(ChangedProvider()).propose(self.catalog, 'a', 'b', evidence=(EVIDENCE,))
        self.assertEqual(caught.exception.code, 'match_stale')
        self.assertEqual(self.catalog.matches(), ())
