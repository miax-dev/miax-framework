"""Identity registry: opaque issuance, types, and retirement."""

from pathlib import Path
import tempfile
import unittest
from uuid import UUID

from miax.identity import Identity, IdentityError, IdentityRegistry
import miax.identity.registry as identity_registry


class IdentityRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = IdentityRegistry()
        self.registry.register_type('miax.core.module/1', authority=self.registry.root, can_issue=True, durable=False)
        self.module = self.registry.issue('miax.core.module/1', issuer=self.registry.root)

    def test_package_does_not_depend_on_core_or_neural(self):
        sources = [Path(identity_registry.__file__).read_text(encoding='utf-8')]
        package = Path(identity_registry.__file__).with_name('__init__.py').read_text(encoding='utf-8')
        sources.append(package)
        for source in sources:
            self.assertNotIn('miax.core', source)
            self.assertNotIn('miax.neural', source)

    def test_mint_resolve_and_root_self_issuance(self):
        with self.assertRaises(TypeError):
            Identity('caller-chosen')
        minted = self.registry.issue('miax.core.module/1', issuer=self.registry.root)
        self.assertIsInstance(UUID(str(minted)), UUID)
        self.assertNotEqual(minted, str(minted))
        self.assertEqual(len({minted, minted}), 1)
        self.assertNotEqual(minted, self.module)
        record = self.registry.resolve(minted)
        self.assertEqual((record.identity, record.type_id, record.issuer, record.generation, record.state),
                         (minted, 'miax.core.module/1', self.registry.root, 1, 'active'))
        self.assertEqual(self.registry.resolve(str(minted)), record)
        root = self.registry.resolve(self.registry.root)
        self.assertEqual(root.issuer, self.registry.root)
        self.assertEqual(root.state, 'active')
        definition = self.registry.definition('miax.core.module/1')
        self.assertEqual((definition.registrar, definition.can_issue, definition.durable),
                         (self.registry.root, True, False))

    def test_type_conflict_and_removal(self):
        again = self.registry.register_type('miax.core.module/1', authority=self.registry.root,
                                            can_issue=True, durable=False)
        self.assertEqual(again, self.registry.definition('miax.core.module/1'))
        with self.assertRaises(IdentityError) as caught:
            self.registry.register_type('miax.core.module/1', authority=self.module, can_issue=True, durable=False)
        self.assertEqual(caught.exception.code, 'conflict')
        with self.assertRaises(IdentityError) as durable:
            self.registry.register_type('miax.core.module/1', authority=self.registry.root, can_issue=True, durable=True)
        self.assertEqual(durable.exception.code, 'conflict')
        with self.assertRaises(IdentityError) as invalid:
            self.registry.register_type('NotAType', authority=self.registry.root, can_issue=False, durable=False)
        self.assertEqual(invalid.exception.code, 'invalid_type')
        with self.assertRaises(IdentityError) as active:
            self.registry.remove_type('miax.core.module/1', authority=self.registry.root)
        self.assertEqual(active.exception.code, 'conflict')
        self.registry.retire(self.module, issuer=self.registry.root)
        self.registry.remove_type('miax.core.module/1', authority=self.registry.root)
        with self.assertRaises(IdentityError) as missing:
            self.registry.definition('miax.core.module/1')
        self.assertEqual(missing.exception.code, 'unknown_type')
        stored = self.registry.register_type('miax.neural.request/1', authority=self.registry.root,
                                             can_issue=False, durable=True)
        self.assertTrue(stored.durable)
        self.assertFalse(stored.can_issue)

    def test_resolve_active_and_retired_identities(self):
        self.registry.register_type('miax.neural.request/1', authority=self.module, can_issue=False, durable=False)
        request = self.registry.issue('miax.neural.request/1', issuer=self.module)
        self.assertEqual(self.registry.resolve(request).state, 'active')
        self.registry.retire(request, issuer=self.module)
        retired = self.registry.resolve(str(request))
        self.assertEqual((retired.identity, retired.state, retired.issuer), (request, 'retired', self.module))
        with self.assertRaises(IdentityError) as caught:
            self.registry.resolve('missing')
        self.assertEqual(caught.exception.code, 'unknown_identity')
        with self.assertRaises(IdentityError) as again:
            self.registry.retire(request, issuer=self.module)
        self.assertEqual(again.exception.code, 'retired')
        with self.assertRaises(IdentityError) as issued:
            self.registry.issue('miax.neural.request/1', issuer=request)
        self.assertEqual(issued.exception.code, 'retired')

    def test_only_the_issuer_can_retire(self):
        self.registry.register_type('miax.neural.request/1', authority=self.module, can_issue=False, durable=False)
        request = self.registry.issue('miax.neural.request/1', issuer=self.module)
        sibling = self.registry.issue('miax.core.module/1', issuer=self.registry.root)
        with self.assertRaises(IdentityError) as caught:
            self.registry.retire(request, issuer=self.registry.root)
        self.assertEqual(caught.exception.code, 'not_an_authority')
        self.assertEqual(self.registry.resolve(request).state, 'active')
        with self.assertRaises(IdentityError) as subject:
            self.registry.retire(self.module, issuer=request)
        self.assertEqual(subject.exception.code, 'not_an_authority')
        self.registry.retire(request, issuer=self.module)
        self.assertEqual(self.registry.resolve(request).state, 'retired')
        self.assertEqual(self.registry.resolve(self.module).state, 'active')
        self.assertEqual(self.registry.resolve(sibling).state, 'active')

    def test_retiring_an_authority_retires_identities_it_issued(self):
        self.registry.register_type('miax.neural.request/1', authority=self.module, can_issue=False, durable=False)
        nested = self.registry.issue('miax.core.module/1', issuer=self.module)
        request = self.registry.issue('miax.neural.request/1', issuer=self.module)
        nested_request = self.registry.issue('miax.neural.request/1', issuer=nested)
        kept = self.registry.issue('miax.neural.request/1', issuer=self.registry.root)
        self.registry.retire(self.module, issuer=self.registry.root)
        for identity in (self.module, nested, request, nested_request):
            self.assertEqual(self.registry.resolve(identity).state, 'retired', identity)
        self.assertEqual(self.registry.resolve(self.registry.root).state, 'active')
        self.assertEqual(self.registry.resolve(kept).state, 'active')

    def test_subject_cannot_register_or_issue(self):
        self.registry.register_type('miax.neural.request/1', authority=self.module, can_issue=False, durable=False)
        subject = self.registry.issue('miax.neural.request/1', issuer=self.module)
        with self.assertRaises(IdentityError) as registered:
            self.registry.register_type('miax.example.kind/1', authority=subject, can_issue=False, durable=False)
        self.assertEqual(registered.exception.code, 'not_an_authority')
        with self.assertRaises(IdentityError) as issued:
            self.registry.issue('miax.neural.request/1', issuer=subject)
        self.assertEqual(issued.exception.code, 'not_an_authority')
        with self.assertRaises(IdentityError) as unknown:
            self.registry.issue('miax.example.missing/1', issuer=self.module)
        self.assertEqual(unknown.exception.code, 'unknown_type')

    def test_issued_by_lists_children_and_relations_are_not_issuance(self):
        self.registry.register_type('miax.neural.request/1', authority=self.module, can_issue=False, durable=False)
        request = self.registry.issue('miax.neural.request/1', issuer=self.module)
        other = self.registry.issue('miax.core.module/1', issuer=self.registry.root)
        issued = self.registry.issued_by(self.module)
        self.assertEqual([record.identity for record in issued], [request])
        self.assertEqual(self.registry.issued_by(self.module, state='retired'), ())
        self.assertEqual(self.registry.issued_by(self.registry.root, type_id='miax.core.module/1')[-1].identity, other)
        edge = self.registry.relate(request, 'uses', other)
        self.assertEqual(self.registry.relate(request, 'uses', other), edge)
        self.assertEqual(self.registry.related(other, 'uses'), (edge,))
        self.assertEqual(self.registry.resolve(request).issuer, self.module)
        with self.assertRaises(IdentityError) as invalid:
            self.registry.relate(request, 'Uses', other)
        self.assertEqual(invalid.exception.code, 'invalid_relation')

    def test_durable_type_cannot_be_issued_without_a_saved_registry(self):
        self.registry.register_type('miax.neural.catalog/1', authority=self.registry.root, can_issue=False, durable=True)
        with self.assertRaises(IdentityError) as caught:
            self.registry.issue('miax.neural.catalog/1', issuer=self.registry.root)
        self.assertEqual(caught.exception.code, 'not_durable')


class SavedIdentityRegistryTests(unittest.TestCase):
    def test_reopen_restores_issuance_retirement_and_relations(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'identities.sqlite'
        with IdentityRegistry(path) as registry:
            root = registry.root
            registry.register_type('miax.core.module/1', authority=root, can_issue=True, durable=False)
            registry.register_type('miax.neural.catalog/1', authority=root, can_issue=False, durable=True)
            module = registry.issue('miax.core.module/1', issuer=root)
            row = registry.issue('miax.neural.catalog/1', issuer=module)
            registry.relate(module, 'owns', row)
            registry.retire(module, issuer=root)
            self.assertEqual(registry.issued_by(module, state='retired')[0].identity, row)
        with IdentityRegistry(path) as reopened:
            self.assertEqual(reopened.root, root)
            self.assertEqual(reopened.resolve(str(row)).state, 'retired')
            self.assertEqual(reopened.resolve(row).issuer, module)
            self.assertEqual(reopened.definition('miax.neural.catalog/1').durable, True)
            self.assertEqual(reopened.related(module)[0].target, row)
            self.assertEqual(reopened.issued_by(root, state='retired')[0].identity, module)
            reopened.remove_type('miax.neural.catalog/1', authority=root)
        with IdentityRegistry(path) as cleared:
            with self.assertRaises(IdentityError) as missing:
                cleared.definition('miax.neural.catalog/1')
            self.assertEqual(missing.exception.code, 'unknown_type')
            self.assertEqual(cleared.resolve(str(row)).type_id, 'miax.neural.catalog/1')
