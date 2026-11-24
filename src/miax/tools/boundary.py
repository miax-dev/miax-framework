"""Folder trust and action checks for agent tools.

Every folder starts untrusted except the agent's own: its home workspace and
worktree containers (``<repo>.roscoe-worktrees`` style folders beside a
repository). The user grants ``read`` or ``full`` access, or blocks a folder.
Rules are inherited by subfolders and the most specific rule wins, so a
subfolder of a trusted folder can still be blocked.

Independent of trust, a few consequential actions ask the user first:
deleting what the agent does not own, administrator privileges, machine-level
commands, publishing to branches the agent does not own, and merging pull
requests. These checks inspect what a tool is asked to do; a command may still
reach other paths through scripts it runs. It is not an operating-system
sandbox.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
import json
from pathlib import Path
import re
import shlex
import subprocess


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
                 worktree_suffix: str = '.roscoe-worktrees', branch_prefix: str = 'roscoe/'):
        self.home = Path(home).expanduser().resolve()
        self.store = Path(store).expanduser() if store else None
        self.worktree_suffix = worktree_suffix
        self.branch_prefix = branch_prefix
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
        """Whether the agent owns ``path``: its home or a worktree container."""
        return (path == self.home or path.is_relative_to(self.home)
                or any(part.endswith(self.worktree_suffix) for part in path.parts))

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
        return self._require(path, Access.FULL)

    def check_delete(self, path: Path) -> Check | None:
        if check := self._require(path, Access.FULL):
            return check
        return None if self.owned(path) else _confirm(f'it deletes {path}, which Roscoe did not create')

    def check_command(self, command: str, cwd: Path) -> Check | None:
        if check := self._require(cwd, Access.FULL):
            return check
        if _ESCALATION.search(command):
            return _confirm('the command requests administrator privileges')
        if _MACHINE.search(command):
            return _confirm('the command changes the machine or its disks')
        if not self.owned(cwd) and _GIT_DESTRUCTIVE.search(command):
            return _confirm('the command discards Git work or history that Roscoe does not own')
        for words in _segments(command):
            if check := self._check_segment(words, cwd):
                return check
        return None

    def _check_segment(self, words: list[str], cwd: Path) -> Check | None:
        program = Path(words[0]).name
        if program in _REMOVERS:
            for target in (self.resolve(word, cwd) for word in words[1:] if not word.startswith('-')):
                if check := self._require(target, Access.FULL):
                    return check
                if not self.owned(target):
                    return _confirm(f'the command deletes {target}, which Roscoe did not create')
        if program == 'gh' and words[1:3] == ['pr', 'merge']:
            return _confirm('merging a pull request needs the user\'s approval')
        if program == 'git':
            arguments = [word for word in words[1:]]
            while arguments and arguments[0].startswith('-'):
                arguments = arguments[2:] if arguments[0] in {'-C', '-c'} else arguments[1:]
            if arguments and arguments[0] == 'push':
                return self._check_push(arguments[1:], cwd)
            if arguments[:2] == ['branch', '-D'] or arguments[:2] == ['branch', '--delete']:
                foreign = [name for name in arguments[2:] if not name.startswith('-')
                           and not name.startswith(self.branch_prefix)]
                if foreign:
                    return _confirm(f'the command deletes branches Roscoe does not own: {", ".join(foreign)}')
        return None

    def _check_push(self, arguments: list[str], cwd: Path) -> Check | None:
        if any(flag in arguments for flag in ('--all', '--mirror', '--tags')):
            return _confirm('the command pushes refs Roscoe does not own')
        positional = [word for word in arguments if not word.startswith('-')]
        refspecs = positional[1:]
        if not refspecs:
            branch = _current_branch(cwd)
            refspecs = [branch] if branch else []
        targets = [spec.lstrip('+').split(':')[-1].removeprefix('refs/heads/') for spec in refspecs]
        targets = [(_current_branch(cwd) or '') if target == 'HEAD' else target for target in targets]
        foreign = [target for target in targets if target and not target.startswith(self.branch_prefix)]
        if not targets or foreign:
            names = ', '.join(foreign) or 'an unknown branch'
            return _confirm(f'the command pushes to {names}, which Roscoe does not own')
        return None


def _confirm(reason: str) -> Check:
    return Check('confirm', f'Confirmation needed: {reason}. Ask the user whether to proceed. If they agree, call '
                            'this tool again with confirmed set to true.')


def _current_branch(cwd: Path) -> str | None:
    try:
        result = subprocess.run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=cwd, capture_output=True,
                                text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    branch = result.stdout.strip()
    return branch if result.returncode == 0 and branch != 'HEAD' else None
