"""Ownership established by managed creation, never inferred from names.

These records support tool checks; they are not protection against arbitrary
code running with the same operating-system identity.
"""

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from uuid import uuid4


class OwnershipError(Exception):
    pass


def git(directory: Path, *arguments: str) -> str:
    result = subprocess.run(['git', '-C', str(directory), *arguments], capture_output=True,
                            text=True, timeout=30)
    if result.returncode:
        raise OwnershipError(f'Git refused the managed ownership operation (exit {result.returncode}). '
                             'Check for an existing branch, changed destination, or unavailable repository.')
    return result.stdout.strip()


def _inode(path: Path) -> list[int]:
    info = path.stat()
    return [info.st_dev, info.st_ino]


class Ownership:
    def __init__(self, store: Path | None = None):
        self.store = store
        self.records: list[dict] = []
        self._baseline: bytes | None = None
        if store is not None and store.exists():
            try:
                self._baseline = store.read_bytes()
                document = json.loads(self._baseline)
            except (OSError, ValueError) as error:
                raise OwnershipError('The tool ownership store could not be read.') from error
            if not isinstance(document, dict) or document.get('format') != 'miax-tool-ownership/1':
                raise OwnershipError('The tool ownership store has an invalid format.')
            records = document.get('records')
            required = {'repository', 'repository_inode', 'ref', 'creation', 'worktree', 'worktree_inode',
                        'gitdir', 'gitdir_inode', 'remote', 'remote_oid'}
            if (not isinstance(records, list) or any(not isinstance(record, dict)
                    or set(record) != required
                    or any(not isinstance(record[key], str) for key in
                           ('repository', 'ref', 'creation', 'worktree', 'gitdir'))
                    or any(not isinstance(record[key], list) or len(record[key]) != 2
                           or any(type(value) is not int for value in record[key])
                           for key in ('repository_inode', 'worktree_inode', 'gitdir_inode'))
                    or any(record[key] is not None and not isinstance(record[key], str)
                           for key in ('remote', 'remote_oid'))
                    or not record['ref'].startswith('refs/heads/')
                    or any(not Path(record[key]).is_absolute() for key in ('repository', 'worktree', 'gitdir'))
                    or re.fullmatch(r'miax-owned:[0-9a-f]{32}', record['creation'].partition('\t')[2]) is None
                    or ((record['remote'] is None) != (record['remote_oid'] is None))
                    or (record['remote_oid'] is not None and
                        re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', record['remote_oid']) is None)
                    for record in records)):
                raise OwnershipError('The tool ownership store has invalid records.')
            self.records = records

    def _reload(self) -> None:
        if self.store is not None:
            current = Ownership(self.store)
            self.records, self._baseline = current.records, current._baseline

    def _save(self) -> None:
        if self.store is None:
            return
        self.store.parent.mkdir(parents=True, exist_ok=True)
        try:
            current = self.store.read_bytes()
        except FileNotFoundError:
            current = None
        if current != self._baseline:
            raise OwnershipError('Ownership records changed during the operation; they were not overwritten.')
        encoded = json.dumps({'format': 'miax-tool-ownership/1', 'records': self.records})
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.store.parent,
                                         prefix='.ownership-', delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(self.store)
            self._baseline = encoded.encode('utf-8')
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _repository(directory: Path) -> Path:
        return Path(git(directory, 'rev-parse', '--path-format=absolute', '--git-common-dir')).resolve()

    def _valid(self, record: dict) -> bool:
        repository = Path(record['repository'])
        try:
            if _inode(repository) != record['repository_inode']:
                return False
            git(repository, 'show-ref', '--verify', record['ref'])
            log = repository / 'logs' / record['ref']
            with log.open(encoding='utf-8') as stream:
                first = stream.readline().rstrip('\n')
            return first == record['creation']
        except (OSError, OwnershipError):
            return False

    def branch(self, directory: Path, ref: str) -> dict | None:
        self._reload()
        if not ref.startswith('refs/heads/'):
            ref = 'refs/heads/' + ref
        try:
            repository = self._repository(directory)
        except (OSError, OwnershipError):
            return None
        return next((record for record in self.records
                     if record['repository'] == str(repository) and record['ref'] == ref and self._valid(record)), None)

    def owns(self, path: Path) -> bool:
        self._reload()
        for record in self.records:
            root = Path(record['worktree'])
            if path != root and not path.is_relative_to(root):
                continue
            if not self._valid(record):
                continue
            try:
                if (_inode(root) == record['worktree_inode']
                        and _inode(Path(record['gitdir'])) == record['gitdir_inode']
                        and Path(git(root, 'rev-parse', '--absolute-git-dir')).resolve() == Path(record['gitdir'])
                        and self._repository(root) == Path(record['repository'])
                        and git(root, 'symbolic-ref', 'HEAD') == record['ref']):
                    return True
            except (OSError, OwnershipError):
                continue
        return False

    def create_worktree(self, repository: Path, path: Path, branch: str, start: str) -> dict:
        self._reload()
        if path.exists() or path.is_symlink():
            raise OwnershipError('A managed worktree needs a new, absent directory.')
        git(repository, 'check-ref-format', '--branch', branch)
        if branch.startswith('-'):
            raise OwnershipError('Invalid branch name.')
        common = self._repository(repository)
        base = git(repository, 'rev-parse', '--verify', '--end-of-options', start + '^{commit}')
        ref = 'refs/heads/' + branch
        nonce = 'miax-owned:' + uuid4().hex
        git(repository, 'update-ref', '--create-reflog', '-m', nonce, ref, base, '0' * len(base))
        # A failed worktree creation deliberately leaves the new ref unowned.
        git(repository, 'worktree', 'add', '--', str(path), branch)
        gitdir = Path(git(path, 'rev-parse', '--absolute-git-dir')).resolve()
        with (common / 'logs' / ref).open(encoding='utf-8') as stream:
            creation = stream.readline().rstrip('\n')
        record = {'repository': str(common), 'repository_inode': _inode(common), 'ref': ref,
                  'creation': creation, 'worktree': str(path), 'worktree_inode': _inode(path),
                  'gitdir': str(gitdir), 'gitdir_inode': _inode(gitdir), 'remote': None, 'remote_oid': None}
        self.records.append(record)
        self._save()
        return {'path': str(path), 'branch': branch}

    def push(self, directory: Path, branch: str, remote: str) -> dict:
        record = self.branch(directory, branch)
        if record is None:
            raise OwnershipError('Only a branch created through the managed operation can be published.')
        if remote.startswith('-'):
            raise OwnershipError('Use a configured remote name.')
        urls = git(directory, 'remote', 'get-url', '--push', '--all', remote).splitlines()
        if len(urls) != 1 or (record['remote'] is not None and record['remote'] != urls[0]):
            raise OwnershipError('The publication destination changed or is ambiguous.')
        ref = record['ref']
        oid = git(directory, 'rev-parse', '--verify', ref)
        expected = record['remote_oid'] or ''
        # An empty lease creates only an absent remote ref; it never adopts one.
        output = git(directory, 'push', '--porcelain', f'--force-with-lease={ref}:{expected}',
                     '--', remote, f'{oid}:{ref}')
        if record['remote'] is None and not any(line.startswith('*\t') for line in output.splitlines()):
            raise OwnershipError('The remote branch already exists; it was not created by this operation.')
        record['remote'], record['remote_oid'] = urls[0], oid
        self._save()
        return {'branch': ref.removeprefix('refs/heads/'), 'remote': remote, 'commit': oid}
