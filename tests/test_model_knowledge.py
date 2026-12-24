from datetime import UTC, datetime, timedelta
from pathlib import Path
import sqlite3
import tempfile
import unittest

from miax.neural.knowledge import ModelEvidence, ModelKnowledge


class ModelKnowledgeTests(unittest.TestCase):
    def test_outcome_evidence_preserves_attribution_and_rejects_replays(self):
        now = datetime.now(UTC)
        with ModelKnowledge(':memory:') as store:
            store.record_outcome('reply', 'connection/model', 'coding', observed_at=now)
            store.record_outcome('other', 'connection/other', 'coding', observed_at=now)
            self.assertTrue(store.record_outcome_evidence(
                'reply', identifier='retry:next', source='implicit-retry', value=0, uncertainty=.9,
                observed_at=now))
            evidence = store.evidence('connection/model', 'coding')
            self.assertEqual((evidence[0].id, evidence[0].source), ('retry:next', 'implicit-retry'))
            self.assertEqual(store.evidence('connection/other', 'coding'), ())
            with self.assertRaises(sqlite3.IntegrityError):
                store.record_outcome_evidence('reply', identifier='retry:next', source='implicit-retry',
                                              value=0, uncertainty=.9, observed_at=now)
            self.assertFalse(store.record_outcome_evidence(
                'unknown', identifier='retry:missing', source='implicit-retry', value=0, uncertainty=.9,
                observed_at=now))

    def test_persistence_disagreement_and_aging(self):
        now = datetime(2026, 12, 24, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'knowledge.sqlite'
            with ModelKnowledge(path) as store:
                store.record(ModelEvidence('m', 'coding', 'benchmark', 1, 0, now - timedelta(days=10), id='old'))
                store.record(ModelEvidence('m', 'coding', 'feedback', 0, 0, now, id='new'))
                store.record(ModelEvidence('m', 'other', 'benchmark', 1, 0, now))
            with ModelKnowledge(path) as store:
                estimate = store.estimate('m', 'coding', now=now, half_life=timedelta(days=10))
                self.assertAlmostEqual(estimate.value, 1 / 3)
                self.assertGreater(estimate.uncertainty, 0)
                self.assertEqual({e.source for e in estimate.evidence}, {'benchmark', 'feedback'})
                weighted = store.estimate('m', 'coding', now=now, half_life=timedelta(days=10),
                                          source_weights={'feedback': 3})
                self.assertLess(weighted.value, estimate.value)
                self.assertIsNone(store.estimate('m', 'missing', now=now, half_life=timedelta(days=10)))

    def test_unknown_and_future_evidence_do_not_create_an_estimate(self):
        now = datetime(2026, 12, 24, tzinfo=UTC)
        with ModelKnowledge(':memory:') as store:
            store.record(ModelEvidence('m', 'chat', 'uncertain', 1, 1, now))
            store.record(ModelEvidence('m', 'chat', 'future', 1, 0, now + timedelta(days=1)))
            self.assertIsNone(store.estimate('m', 'chat', now=now, half_life=timedelta(days=1)))
            with self.assertRaises(ValueError):
                store.estimate('m', 'chat', now=now, half_life=timedelta(0))

    def test_invalid_evidence_duplicate_and_foreign_database_are_rejected(self):
        now = datetime(2026, 12, 24, tzinfo=UTC)
        with self.assertRaises(ValueError):
            ModelEvidence('m', 'chat', 'source', float('nan'), 0, now)
        with self.assertRaises(ValueError):
            ModelEvidence('m', 'chat', 'source', 1, 0, datetime(2026, 1, 1))
        with ModelKnowledge(':memory:') as store:
            item = ModelEvidence('m', 'chat', 'source', 1, 0, now)
            store.record(item)
            with self.assertRaises(sqlite3.IntegrityError):
                store.record(item)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'foreign.sqlite'
            with sqlite3.connect(path) as db:
                db.execute('CREATE TABLE unrelated (id INTEGER)')
            with self.assertRaises(ValueError):
                ModelKnowledge(path)

    def test_feedback_is_atomic_and_requires_a_known_outcome(self):
        now = datetime(2026, 12, 24, tzinfo=UTC)
        with ModelKnowledge(':memory:') as store:
            store.record_outcome('reply', 'connection/model', 'coding', observed_at=now)
            with self.assertRaises(KeyError):
                store.record_feedback('missing', positive=True, observed_at=now)
            store.record_feedback('reply', positive=False, observed_at=now, note='Not helpful')
            self.assertEqual(store.evidence('connection/model', 'coding')[0].value, 0)
            with self.assertRaises(ValueError):
                store.record_feedback('reply', positive=True, observed_at=now)
            self.assertEqual(len(store.evidence('connection/model', 'coding')), 1)
