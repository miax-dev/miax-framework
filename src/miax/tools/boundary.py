"""Folder trust and action checks for agent tools.

Every folder starts untrusted except the host-selected home workspace and
explicitly recorded managed worktrees. Names do not establish ownership.
The user grants ``read`` or ``full`` access, or blocks a folder.
Rules are inherited by subfolders and the most specific rule wins, so a
subfolder of a trusted folder can still be blocked.

Independent of trust, a few consequential actions ask the user first:
deleting what the agent does not own, administrator privileges, machine-level
commands, publishing to branches the agent does not own, merging pull
requests, and changing protected paths. The application protects what changes
the agent itself, such as its trust rules and the code it runs, and may add a
command guard for commands that restart or update it. These checks inspect
what a tool is asked to do; a command may still reach other paths through
scripts it runs. It is not an operating-system sandbox.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
import json
from pathlib import Path
import re
import shlex
import subprocess
from .ownership import Ownership, OwnershipError, git


class Access(StrEnum):
    BLOCKED = 'blocked'
    READ = 'read'
    FULL = 'full'


@dataclass(frozen=True)
class Check:
    """Why an action cannot run yet. ``code`` is untrusted, blocked or confirm."""

    code: str
    message: str


_ESCALATION = re.compile(r'(^|[;&|(`]\s*|\$\(\s*)(sudo|doas|su)\b')
_MACHINE = re.compile(r'\b(mkfs(\.\w+)?|diskutil\s+(erase\w*|partition\w*|unmount\w*)|shutdown|reboot|halt|'
                      r'launchctl\s+(unload|bootout|disable)|dd\s+[^|;&]*\bof=)')
_GIT_DESTRUCTIVE = re.compile(r'\bgit\s+(?:-\S+\s+)*(reset\s+[^;&|]*--hard|clean\s+[^;&|]*-\w*f|filter-branch|'
                              r'filter-repo|stash\s+(drop|clear)|checkout\s+[^;&|]*--\s+\.|restore\s+[^;&|]*\.)')
_GIT_WORKTREE_WRITERS = frozenset({'checkout', 'switch', 'pull', 'merge', 'rebase', 'reset', 'restore', 'stash',
                                   'cherry-pick', 'revert', 'am', 'apply'})
_SEPARATORS = frozenset({';', '&&', '||', '|', '&'})
_REMOVERS = frozenset({'rm', 'rmdir', 'unlink', 'trash', 'shred'})


def _words(command: str) -> list[str]:
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        return command.split()


def _segments(command: str) -> list[list[str]]:
    segments: list[list[str]] = [[]]
    for word in _words(command):
        if word in _SEPARATORS:
            segments.append([])
        else:
            segments[-1].append(word)
    return [segment for segment in segments if segment]


class FolderTrust:
    """Persistent folder access rules plus checks for consequential actions."""

    def __init__(self, home: str | Path, *, store: str | Path | None = None,
                 ownership_store: str | Path | None = None,
                 protected: Mapping[str | Path, str] | None = None,
                 command_guard: Callable[[Sequence[str], Path], str | None] | None = None):
        """``protected`` maps paths to why changing them needs confirmation, even
        where the agent is trusted. ``command_guard`` receives each command
        segment's words and directory and returns such a reason, or None."""
        self.home = Path(home).expanduser().resolve()
        self.store = Path(store).expanduser() if store else None
        ownership_path = (Path(ownership_store).expanduser().resolve() if ownership_store else
                          self.store.with_name(self.store.stem + '-ownership.json').resolve() if self.store else None)
        self.ownership = Ownership(ownership_path)
        self.command_guard = command_guard
        self._code = {Path(path).expanduser().resolve(): reason for path, reason in (protected or {}).items()}
        self._protected = dict(self._code)
        if self.store:
            self._protected[self.store.resolve()] = 'it changes the folder trust rules'
        if ownership_path:
            self._protected[ownership_path] = 'it changes the managed ownership records'
        self._rules: dict[Path, Access] = {}
        if self.store and self.store.is_file():
            for path, access in json.loads(self.store.read_text(encoding='utf-8')).get('rules', {}).items():
                self._rules[Path(path)] = Access(access)

    @property
    def default(self) -> Path:
        return self.home

    def resolve(self, path: str | Path, cwd: Path | None = None) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = (cwd or self.home) / candidate
        return candidate.resolve()

    def owned(self, path: Path) -> bool:
        """Whether the host allocated this path or managed creation still owns it."""
        return (path == self.home or path.is_relative_to(self.home)
                or self.ownership.owns(path))

    def access(self, path: Path) -> Access | None:
        """The effective access for ``path``; None when nobody decided yet."""
        best: tuple[int, Access] | None = None
        for root, access in self._rules.items():
            if (path == root or path.is_relative_to(root)) and (best is None or len(root.parts) > best[0]):
                best = (len(root.parts), access)
        if best and best[1] is Access.BLOCKED:
            return Access.BLOCKED
        if self.owned(path):
            return Access.FULL
        return best[1] if best else None

    def protection(self, path: Path) -> str | None:
        """Why changing ``path`` needs confirmation, if it is protected."""
        for root, reason in self._protected.items():
            if path == root or path.is_relative_to(root):
                return reason
        return None

    def rules(self) -> dict[str, str]:
        return {str(path): access.value for path, access in sorted(self._rules.items())}

    def set(self, path: str | Path, access: Access | None) -> Path:
        """Record the user's decision for a folder; None removes its rule."""
        target = self.resolve(path)
        if access is None:
            self._rules.pop(target, None)
        else:
            self._rules[target] = Access(access)
        if self.store:
            self.store.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.store.with_suffix('.tmp')
            temporary.write_text(json.dumps({'rules': self.rules()}, indent=2), encoding='utf-8')
            temporary.replace(self.store)
        return target

    def _require(self, path: Path, needed: Access) -> Check | None:
        access = self.access(path)
        if access is Access.BLOCKED:
            return Check('blocked', f'The user blocked access to {path}. Do not use it or ask again unless the '
                                    'user brings it up.')
        if access is Access.FULL or (access is Access.READ and needed is Access.READ):
            return None
        folder = path if path.is_dir() else path.parent
        wanted = 'read' if needed is Access.READ else 'full'
        current = ' (currently read-only)' if access is Access.READ else ''
        return Check('untrusted', f'{folder} is not trusted for {wanted} access{current}. Ask the user whether to '
                                  f'trust it (read-only or full), or a parent folder, or block it. Then record '
                                  'their answer with set_folder_trust and try again.')

    def check_read(self, path: Path) -> Check | None:
        return self._require(path, Access.READ)

    def check_change(self, path: Path) -> Check | None:
        if self.ownership.store == path:
            return Check('blocked', 'Ownership records are writable only by managed operations.')
        if check := self._require(path, Access.FULL):
            return check
        return _confirm(reason) if (reason := self.protection(path)) else None

    def check_delete(self, path: Path) -> Check | None:
        if self.ownership.store is not None and (
                self.ownership.store == path or self.ownership.store.is_relative_to(path)):
            return Check('blocked', 'This deletion would remove managed ownership records.')
        if check := self._require(path, Access.FULL):
            return check
        if reason := self.protection(path):
            return _confirm(reason)
        return None if self.owned(path) else _confirm(f'it deletes {path}, which the agent did not create')

    def check_command(self, command: str, cwd: Path) -> Check | None:
        if check := self._require(cwd, Access.FULL):
            return check
        if reason := self.protection(cwd):
            return _confirm(reason, shell=True)
        if _ESCALATION.search(command):
            return _confirm('the command requests administrator privileges')
        if _MACHINE.search(command):
            return _confirm('the command changes the machine or its disks')
        if not self.owned(cwd) and _GIT_DESTRUCTIVE.search(command):
            return _confirm('the command discards Git work or history that the agent does not own')
        for words in _segments(command):
            if check := self._check_segment(words, cwd):
                return check
        return None

    def _check_segment(self, words: list[str], cwd: Path) -> Check | None:
        if self.command_guard and (reason := self.command_guard(words, cwd)):
            return _confirm(reason)
        for word in words:
            value = word.split('=', 1)[-1] if word.startswith('-') else word
            if self.ownership.store is not None and self.resolve(value, cwd) == self.ownership.store:
                return Check('blocked', 'Ownership records cannot be modified through ordinary shell commands.')
            if ('/' in value or value.startswith(('~', '.'))) and (reason := self.protection(self.resolve(value, cwd))):
                return _confirm(reason, shell=True)
        program = Path(words[0]).name
        if program in _REMOVERS:
            for target in (self.resolve(word, cwd) for word in words[1:] if not word.startswith('-')):
                if self.ownership.store is not None and (
                        self.ownership.store == target or self.ownership.store.is_relative_to(target)):
                    return Check('blocked', 'This command would remove managed ownership records.')
                if check := self._require(target, Access.FULL):
                    return check
                if not self.owned(target):
                    return _confirm(f'the command deletes {target}, which the agent did not create')
        if program == 'gh' and words[1:3] == ['pr', 'merge']:
            return _confirm('merging a pull request needs the user\'s approval')
        if program == 'git':
            arguments = [word for word in words[1:]]
            directory = cwd
            while arguments and arguments[0].startswith('-'):
                if arguments[0] == '-C' and len(arguments) > 1:
                    directory = self.resolve(arguments[1], directory)
                    arguments = arguments[2:]
                elif arguments[0] in {'--no-pager', '--literal-pathspecs'}:
                    arguments = arguments[1:]
                else:
                    return _confirm('the Git options change or obscure the target repository or configuration')
            if check := self._require(directory, Access.FULL):
                return check
            if not self.owned(directory) and _GIT_DESTRUCTIVE.search('git ' + shlex.join(arguments)):
                return _confirm('the command discards Git work or history that the agent does not own')
            if arguments and arguments[0] == 'push':
                return self._check_push(arguments[1:], directory)
            if arguments and arguments[0] in {'update-ref', 'symbolic-ref'}:
                return _confirm('direct ref changes bypass managed branch creation and need a user decision')
            if arguments and arguments[0] in _GIT_WORKTREE_WRITERS and (reason := self._protected_in_repository(directory)):
                return _confirm(f'the Git command can update {reason}')
            if arguments and arguments[0] == 'branch' and any(
                    flag in arguments for flag in ('-d', '-D', '--delete')):
                foreign = [name for name in arguments[1:] if not name.startswith('-')
                           and self.ownership.branch(directory, name) is None]
                if foreign:
                    return _confirm(f'the command deletes branches the agent does not own: {", ".join(foreign)}')
            if arguments and arguments[0] == 'branch' and any(
                    flag in arguments for flag in ('-m', '-M', '--move', '-c', '-C', '--copy', '-f', '--force')):
                return _confirm('branch renaming, copying or forced replacement needs an explicit decision')
            if arguments and arguments[0] == 'branch' and any(
                    flag.startswith('-') and flag not in {
                        '-d', '-D', '--delete', '--list', '-l', '--show-current', '-v', '-vv',
                        '-a', '-r', '--all', '--remotes', '--no-color', '--',
                    } for flag in arguments[1:]):
                return _confirm('the branch options may change refs outside managed ownership')
        return None

    def _check_push(self, arguments: list[str], cwd: Path) -> Check | None:
        positional = []
        options = True
        for word in arguments:
            if word == '--' and options:
                options = False
            elif options and word.startswith('-'):
                if word not in {'-u', '--set-upstream', '--porcelain', '--dry-run', '-n', '--verbose', '-v',
                                 '--quiet', '-q', '--atomic', '--delete', '-d', '--force', '-f',
                                 '--force-with-lease'} and not word.startswith('--force-with-lease='):
                    return _confirm('the push options make its destination ambiguous')
            else:
                positional.append(word)
        if len(positional) < 2:
            return _confirm('name the remote and exact destination ref; implicit push configuration is not ownership')
        try:
            urls = git(cwd, 'remote', 'get-url', '--push', '--all', positional[0]).splitlines()
        except (OSError, OwnershipError):
            return _confirm('the push destination is not one recorded configured remote')
        if len(urls) != 1:
            return _confirm('the push has multiple destinations')
        refspecs = positional[1:]
        for spec in refspecs:
            source, separator, target = spec.lstrip('+').partition(':')
            target = target if separator else source
            if target == 'HEAD':
                target = _current_branch(cwd) or ''
            if not target or '*' in target or (target.startswith('refs/') and not target.startswith('refs/heads/')):
                return _confirm('the push destination is not an exact owned branch')
            record = self.ownership.branch(cwd, target)
            if record is None or record['remote'] != urls[0] or record['remote_oid'] is None:
                return _confirm('the destination branch is not recorded as owned; use push_owned_branch for '
                                'the first publication of a managed branch')
            source = (_current_branch(cwd) or '') if source == 'HEAD' else source.removeprefix('refs/heads/')
            if source and source != record['ref'].removeprefix('refs/heads/'):
                return _confirm('an owned source does not authorize publishing different contents to this ref')
        return None


    def _protected_in_repository(self, cwd: Path) -> str | None:
        if not self._code or not cwd.is_dir():
            return None
        try:
            result = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=cwd, capture_output=True, text=True,
                                    timeout=5)
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        top = Path(result.stdout.strip()).resolve()
        return next((f'{path}; {reason}' for path, reason in self._code.items() if path.is_relative_to(top)), None)


def _confirm(reason: str, *, shell: bool = False) -> Check:
    hint = ' To only read files there, use read_file instead.' if shell else ''
    return Check('confirm', f'Confirmation needed: {reason}. Ask the user whether to proceed. If they agree, call '
                            f'this tool again with confirmed set to true.{hint}')


def _current_branch(cwd: Path) -> str | None:
    try:
        result = subprocess.run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=cwd, capture_output=True,
                                text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    branch = result.stdout.strip()
    return branch if result.returncode == 0 and branch != 'HEAD' else None
