import asyncio
from pathlib import Path
import subprocess
import tempfile
import unittest

from miax.tools import Access, FolderTrust, file_tools
from miax.tools.ownership import OwnershipError, git


class OwnershipTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.repository = self.root / 'repository'
        self.repository.mkdir()
        git(self.repository, 'init', '-q', '-b', 'master')
        git(self.repository, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
            'commit', '--allow-empty', '-qm', 'initial')
        self.remote = self.root / 'remote.git'
        subprocess.run(['git', 'init', '--bare', '-q', str(self.remote)], check=True)
        git(self.repository, 'remote', 'add', 'origin', str(self.remote))
        self.trust = FolderTrust(self.root / 'home', store=self.root / 'trust.json')
        self.trust.set(self.root, Access.FULL)
        self.path = self.root / 'feature-worktree'

    def create(self):
        self.trust.ownership.create_worktree(self.repository, self.path, 'feature/ordinary', 'master')

    def test_managed_creation_survives_reload_but_names_do_not_confer_ownership(self):
        self.assertFalse(self.trust.owned(self.root / 'fake.agent-worktrees' / 'x'))
        self.create()
        self.assertTrue(self.trust.owned(self.path / 'new-file'))
        self.assertIsNone(self.trust.check_delete(self.path / 'new-file'))
        reloaded = FolderTrust(self.root / 'home', store=self.root / 'trust.json')
        self.assertTrue(reloaded.owned(self.path / 'new-file'))
        self.assertIsNone(reloaded.ownership.branch(self.repository, 'master'))
        self.assertIsNotNone(reloaded.ownership.branch(self.repository, 'feature/ordinary'))

    def test_switch_rename_and_recreation_do_not_inherit_ownership(self):
        self.create()
        git(self.path, 'switch', '--detach')
        self.assertFalse(self.trust.owned(self.path))
        git(self.repository, 'branch', '-m', 'feature/ordinary', 'feature/renamed')
        self.assertIsNone(self.trust.ownership.branch(self.repository, 'feature/renamed'))
        git(self.repository, 'branch', 'feature/ordinary', 'master')
        self.assertIsNone(self.trust.ownership.branch(self.repository, 'feature/ordinary'))

    def test_first_publication_never_adopts_an_existing_remote_branch(self):
        self.create()
        git(self.repository, 'push', 'origin', 'master:refs/heads/feature/ordinary')
        with self.assertRaises(OwnershipError):
            self.trust.ownership.push(self.path, 'feature/ordinary', 'origin')
        self.assertIsNone(self.trust.ownership.branch(self.path, 'feature/ordinary')['remote'])

    def test_pushes_use_exact_repository_remote_and_destination(self):
        self.create()
        self.assertEqual(self.trust.check_command('git push origin feature/ordinary', self.path).code, 'confirm')
        self.trust.ownership.push(self.path, 'feature/ordinary', 'origin')
        self.assertIsNone(self.trust.check_command(
            'git push -u origin HEAD:refs/heads/feature/ordinary', self.path))
        for command in (
            'git push origin feature/ordinary:master',
            'git push origin master:feature/ordinary',
            'git push origin --all',
            'git push',
            'git -c remote.origin.pushurl=elsewhere push origin feature/ordinary',
        ):
            self.assertEqual(self.trust.check_command(command, self.path).code, 'confirm', command)
        other = self.root / 'other'
        other.mkdir()
        git(other, 'init', '-q', '-b', 'master')
        git(other, 'remote', 'add', 'origin', str(self.remote))
        self.assertEqual(self.trust.check_command(
            f'git -C {other} push origin feature/ordinary', self.path).code, 'confirm')
        git(self.repository, 'remote', 'set-url', '--push', 'origin', str(self.root / 'elsewhere.git'))
        self.assertEqual(self.trust.check_command('git push origin feature/ordinary', self.path).code, 'confirm')

    def test_ordinary_tools_cannot_edit_or_remove_the_ownership_store(self):
        self.create()
        store = self.trust.ownership.store
        self.assertEqual(self.trust.check_change(store).code, 'blocked')
        self.assertEqual(self.trust.check_delete(store.parent).code, 'blocked')
        result = asyncio.run(file_tools(self.trust).invoke(
            'write_file', {'path': str(store), 'content': '{}', 'confirmed': True}))
        self.assertEqual(result.code, 'denied')
        self.assertEqual(self.trust.check_command(f'rm -rf {store.parent}', self.path).code, 'blocked')

    def test_corrupt_records_fail_explicitly_instead_of_granting_access(self):
        self.create()
        self.trust.ownership.store.write_text('{"format":"miax-tool-ownership/1","records":[{}]}')
        with self.assertRaises(OwnershipError):
            FolderTrust(self.root / 'home', store=self.root / 'trust.json')
        with self.assertRaises(OwnershipError):
            self.trust.ownership.branch(self.repository, 'feature/ordinary')

    def test_removing_the_record_revokes_in_memory_ownership(self):
        self.create()
        self.trust.ownership.store.unlink()
        self.assertFalse(self.trust.owned(self.path))
        self.assertIsNone(self.trust.ownership.branch(self.repository, 'feature/ordinary'))
