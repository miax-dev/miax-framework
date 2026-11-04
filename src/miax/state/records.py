"""Assistant-owned state, separate from optional verbatim recordings."""

from dataclasses import dataclass
from hashlib import sha256


@dataclass(frozen=True)
class AssistantIdentity:
    id: str
    name: str

    def __post_init__(self):
        object.__setattr__(self, 'id', validate_text(self.id, 128, 'Assistant ID'))
        object.__setattr__(self, 'name', validate_text(self.name, 128, 'Assistant name'))


@dataclass(frozen=True)
class MemoryEntry:
    id: str
    assistant_id: str
    key: str
    content: str
    updated_at: float


@dataclass(frozen=True)
class ContinuityNote:
    id: str
    assistant_id: str
    focus: str
    outcome: str
    terms: tuple[str, ...]
    input_hash: str
    source: str | None
    updated_at: float
    dependencies: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Recording:
    id: str
    assistant_id: str
    title: str
    created_at: float


@dataclass(frozen=True)
class RecordedTurn:
    id: str
    assistant_id: str
    recording_id: str
    content: str
    reply: str
    connection_id: str
    model: str
    created_at: float


class StateError(Exception):
    """A safe state-operation failure, independent of HTTP."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code

def validate_text(value: str, maximum: int, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise StateError('invalid_state', f'{label} must contain 1–{maximum} characters.')
    return value.strip()



def memory_version(key: str, content: str) -> str:
    return sha256((key + "\0" + content).encode()).hexdigest()
