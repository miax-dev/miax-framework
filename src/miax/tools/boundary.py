"""A light action boundary for agent tools.

Agent tools act freely inside the host's workspace roots. Only a few
consequential actions ask the model to confirm with the user first: changing
or deleting files outside the roots, privilege escalation, publishing
(``git push``) and a short list of machine-level commands. This is a
conversational safety net, not a sandbox; shell heuristics can be bypassed.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re
import shlex

_ESCALATION = re.compile(r'(^|[;&|(`]\s*|\$\(\s*)(sudo|doas|su)\b')
_PUBLISH = re.compile(r'\bgit\s+(?:-\S+\s+)*push\b')
_MACHINE = re.compile(r'\b(mkfs(\.\w+)?|diskutil\s+(erase\w*|partition\w*|unmount\w*)|shutdown|reboot|halt|'
                      r'launchctl\s+(unload|bootout|disable)|dd\s+[^|;&]*\bof=)')
_SEPARATORS = frozenset({';', '&&', '||', '|', '&'})


def confirmation(reason: str) -> str:
    return (f'Confirmation needed: {reason}. Ask the user whether to proceed. If they agree, call this tool '
            'again with confirmed set to true.')


@dataclass(frozen=True)
class Boundary:
    """Workspace roots inside which agent tools need no confirmation."""

    roots: tuple[Path, ...]

    def __init__(self, roots: Sequence[str | Path]):
        resolved = tuple(Path(root).expanduser().resolve() for root in roots)
        if not resolved:
            raise ValueError('A boundary needs at least one workspace root.')
        object.__setattr__(self, 'roots', resolved)

    @property
    def default(self) -> Path:
        return self.roots[0]

    def resolve(self, path: str | Path, cwd: Path | None = None) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = (cwd or self.default) / candidate
        return candidate.resolve()

    def inside(self, path: Path) -> bool:
        return any(path == root or path.is_relative_to(root) for root in self.roots)

    def check_change(self, path: Path) -> str | None:
        """Why changing or deleting ``path`` needs confirmation, or None."""
        return None if self.inside(path) else f'{path} is outside the workspace'

    def check_command(self, command: str, cwd: Path) -> str | None:
        """Why running ``command`` needs confirmation, or None."""
        if _ESCALATION.search(command):
            return 'the command requests administrator privileges'
        if _PUBLISH.search(command):
            return 'the command publishes with git push'
        if _MACHINE.search(command):
            return 'the command changes the machine or its disks'
        for target in self._removed(command):
            path = self.resolve(target, cwd)
            if not self.inside(path):
                return f'the command removes {path}, outside the workspace'
        return None

    @staticmethod
    def _removed(command: str) -> list[str]:
        try:
            lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            words = list(lexer)
        except ValueError:
            return []
        targets: list[str] = []
        removing = False
        expecting_command = True
        for word in words:
            if word in _SEPARATORS:
                removing, expecting_command = False, True
                continue
            if expecting_command:
                removing = Path(word).name in {'rm', 'rmdir', 'unlink', 'trash', 'shred'}
                expecting_command = False
                continue
            if removing and not word.startswith('-'):
                targets.append(word)
        return targets
