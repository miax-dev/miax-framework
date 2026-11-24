"""Identity values and the optional identity registry."""

import copy
from pathlib import Path
import pickle
import sqlite3
import tempfile
import unittest
from uuid import UUID

from miax.identity import Identity, IdentityError, IdentityRegistry
import miax.identity as identity_package


class IdentityValueTests(unittest.TestCase):
    def test_package_does_not_depend_on_other_components(self):
        for path in Path(identity_package.__file__).parent.glob('*.py'):
            source = path.read_text(encoding='utf-8')
            for name in ('miax.core', 'miax.neural', 'miax.event', 'miax.tools'):
                self.assertNotIn(name, source, path.name)

    def test_values_wrap_a_uuid_or_a_name(self):
        minted = Identity.new()
        self.assertIsInstance(minted.uuid, UUID)
        self.assertEqual(Identity(str(minted)), minted)
        self.assertEqual(Identity(minted), minted)
        self.assertNotEqual(minted, str(minted))
        self.assertEqual(len({Identity('miax.neural'), Identity('miax.neural')}), 1)
        self.assertIsNone(Identity('miax.neural').uuid)
        for invalid in ('', ' padded', 'x' * 257, 1, None):
            with self.subTest(invalid=invalid), self.assertRaises((TypeError, ValueError)):
                Identity(invalid)

    def test_values_are_immutable_and_copy_as_themselves(self):
        identity = Identity('miax.neural')
        with self.assertRaises(AttributeError):
            identity.text = 'other'
        self.assertIs(copy.deepcopy(identity), identity)
        self.assertEqual(pickle.loads(pickle.dumps(identity)), identity)


class IdentityRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = IdentityRegistry()

    def test_record_resolve_and_retire(self):
        issued = self.registry.issue('miax.test.thing/1')
        named = Identity('miax.neural')
        record = self.registry.record(named, 'miax.core.module/1')
        self.assertEqual(self.registry.record(named, 'miax.core.module/1'), record)
        with self.assertRaises(IdentityError) as conflict:
            self.registry.record(named, 'miax.test.thing/1')
        self.assertEqual(conflict.exception.code, 'conflict')
        self.assertEqual(self.registry.resolve(str(issued)).type_id, 'miax.test.thing/1')
        self.assertEqual(self.registry.retire(issued).state, 'retired')
        self.assertEqual(self.registry.retire(issued).state, 'retired')
        self.assertEqual([item.identity for item in self.registry.records(state='active')], [named])
        with self.assertRaises(IdentityError) as invalid:
            self.registry.issue('NotAType')
        self.assertEqual(invalid.exception.code, 'invalid_type')
        with self.assertRaises(IdentityError) as missing:
            self.registry.resolve('missing')
        self.assertEqual(missing.exception.code, 'unknown_identity')

    def test_relations_and_forget(self):
        first, second = self.registry.issue('miax.test.thing/1'), self.registry.issue('miax.test.thing/1')
        link = self.registry.relate(first, 'uses', second)
        self.assertEqual(self.registry.relate(first, 'uses', second), link)
        self.assertEqual(self.registry.related(second, 'uses'), (link,))
        with self.assertRaises(IdentityError) as invalid:
            self.registry.relate(first, 'Uses', second)
        self.assertEqual(invalid.exception.code, 'invalid_relation')
        self.registry.forget(second)
        self.assertEqual(self.registry.related(first), ())
        with self.assertRaises(IdentityError):
            self.registry.resolve(second)

    def test_retirement_does_not_cascade_or_require_a_creator(self):
        parent, child = self.registry.issue('miax.test.thing/1'), self.registry.issue('miax.test.thing/1')
        self.registry.relate(parent, 'owns', child)
        self.registry.retire(parent)
        self.assertEqual(self.registry.resolve(child).state, 'active')

    def test_closed_registry_refuses_changes(self):
        self.registry.close()
        with self.assertRaises(IdentityError) as closed:
            self.registry.issue('miax.test.thing/1')
        self.assertEqual(closed.exception.code, 'closed')


class SavedIdentityRegistryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'identities.sqlite'

    def test_reopen_restores_records_and_relations(self):
        with IdentityRegistry(self.path) as registry:
            module = registry.record(Identity('miax.neural'), 'miax.core.module/1').identity
            row = registry.issue('miax.test.row/1')
            gone = registry.issue('miax.test.row/1')
            registry.relate(module, 'owns', row)
            registry.relate(module, 'owns', gone)
            registry.retire(row)
            registry.forget(gone)
        with IdentityRegistry(self.path) as reopened:
            self.assertEqual(reopened.resolve(row).state, 'retired')
            self.assertEqual([link.target for link in reopened.related(module)], [row])
            with self.assertRaises(IdentityError):
                reopened.resolve(gone)

    def test_one_registry_owns_the_file(self):
        with IdentityRegistry(self.path):
            with self.assertRaises(IdentityError) as caught:
                IdentityRegistry(self.path)
            self.assertEqual(caught.exception.code, 'in_use')
        IdentityRegistry(self.path).close()

    def test_a_failed_write_leaves_memory_and_file_unchanged(self):
        with IdentityRegistry(self.path) as registry:
            identity = registry.issue('miax.test.row/1')
            registry._db.execute(
                "CREATE TEMP TRIGGER refuse BEFORE UPDATE ON identity_records BEGIN SELECT RAISE(ABORT, 'refused'); END")
            with self.assertRaises(sqlite3.IntegrityError):
                registry.retire(identity)
            self.assertEqual(registry.resolve(identity).state, 'active')
        with IdentityRegistry(self.path) as reopened:
            self.assertEqual(reopened.resolve(identity).state, 'active')
