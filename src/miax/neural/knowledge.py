"""Caller-owned, attributed model evidence and time-weighted estimates."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
import math
from pathlib import Path
import sqlite3
from uuid import uuid4


def _instant(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError('Evidence timestamps must be timezone-aware.')
    return value.astimezone(UTC)


@dataclass(frozen=True)
class ModelEvidence:
    model: str
    area: str
    source: str
    value: float
    uncertainty: float
    observed_at: datetime
    id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip()
               for value in (self.id, self.model, self.area, self.source)):
            raise ValueError('Evidence requires an ID, model, task area and source.')
        for value in (self.value, self.uncertainty):
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Evidence value and uncertainty must be finite numbers between 0 and 1.')
        object.__setattr__(self, 'observed_at', _instant(self.observed_at))


@dataclass(frozen=True)
class ModelEstimate:
    value: float
    uncertainty: float
    evidence: tuple[ModelEvidence, ...]


class ModelKnowledge:
    """A host-located evidence store; the caller owns sources and weighting policy."""

    def __init__(self, path: str | Path):
        self._db = sqlite3.connect(str(path))
        application = self._db.execute('PRAGMA application_id').fetchone()[0]
        version = self._db.execute('PRAGMA user_version').fetchone()[0]
        existing = self._db.execute("SELECT 1 FROM sqlite_master WHERE type='table'").fetchone()
        if (application not in {0, 1296646475} or version not in {0, 1}
                or (application == 0 and existing is not None)):
            self._db.close()
            raise ValueError('This is not a supported MIAX model knowledge store.')
        self._db.executescript('''
            CREATE TABLE IF NOT EXISTS evidence (
                id TEXT PRIMARY KEY, model TEXT NOT NULL, area TEXT NOT NULL,
                source TEXT NOT NULL, value REAL NOT NULL, uncertainty REAL NOT NULL,
                observed_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS evidence_model_area ON evidence(model, area);
            CREATE TABLE IF NOT EXISTS outcomes (
                id TEXT PRIMARY KEY, model TEXT NOT NULL, area TEXT NOT NULL,
                observed_at TEXT NOT NULL, feedback INTEGER, feedback_note TEXT
            );
            PRAGMA application_id=1296646475;
            PRAGMA user_version=1;
        ''')

    def close(self) -> None:
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def record(self, evidence: ModelEvidence) -> None:
        """Append one attributed observation without replacing prior evidence."""
        with self._db:
            self._db.execute('INSERT INTO evidence VALUES (?, ?, ?, ?, ?, ?, ?)',
                             (evidence.id, evidence.model, evidence.area, evidence.source,
                              evidence.value, evidence.uncertainty, evidence.observed_at.isoformat()))

    def evidence(self, model: str, area: str) -> tuple[ModelEvidence, ...]:
        rows = self._db.execute(
            'SELECT id, model, area, source, value, uncertainty, observed_at FROM evidence '
            'WHERE model=? AND area=? ORDER BY observed_at, id', (model, area))
        return tuple(ModelEvidence(model=row[1], area=row[2], source=row[3], value=row[4],
                                   uncertainty=row[5], observed_at=datetime.fromisoformat(row[6]),
                                   id=row[0]) for row in rows)

    def record_outcome(self, identifier: str, model: str, area: str, *, observed_at: datetime) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (identifier, model, area)):
            raise ValueError('An outcome requires an ID, model and task area.')
        with self._db:
            self._db.execute('INSERT INTO outcomes (id, model, area, observed_at) VALUES (?, ?, ?, ?)',
                             (identifier, model, area, _instant(observed_at).isoformat()))

    def record_feedback(self, identifier: str, *, positive: bool, observed_at: datetime,
                        note: str | None = None) -> None:
        """Record one user rating and its evidence atomically against an existing outcome."""
        if type(positive) is not bool or (note is not None and
                                           (not isinstance(note, str) or len(note) > 2000)):
            raise ValueError('Feedback requires a boolean rating and an optional note of at most 2000 characters.')
        observed_at = _instant(observed_at)
        with self._db:
            self._db.execute('BEGIN IMMEDIATE')
            outcome = self._db.execute('SELECT model, area, observed_at, feedback FROM outcomes WHERE id=?',
                                       (identifier,)).fetchone()
            if outcome is None:
                raise KeyError(identifier)
            if outcome[3] is not None:
                raise ValueError('This outcome already has feedback.')
            if observed_at < datetime.fromisoformat(outcome[2]):
                raise ValueError('Feedback cannot precede its outcome.')
            self._db.execute('UPDATE outcomes SET feedback=?, feedback_note=? WHERE id=?',
                             (int(positive), note, identifier))
            self._db.execute('INSERT INTO evidence VALUES (?, ?, ?, ?, ?, ?, ?)',
                             (f'feedback:{identifier}', outcome[0], outcome[1], 'user-feedback',
                              float(positive), 0.1, observed_at.isoformat()))

    def record_outcome_evidence(self, outcome_id: str, *, identifier: str, source: str, value: float,
                                uncertainty: float, observed_at: datetime) -> bool:
        """Append a host-supplied observation for an outcome; return false if it is unknown."""
        if not isinstance(outcome_id, str) or not outcome_id.strip():
            raise ValueError('Outcome ID is required.')
        prototype = ModelEvidence('_', '_', source, value, uncertainty, observed_at, identifier)
        observed_at = prototype.observed_at
        with self._db:
            outcome = self._db.execute('SELECT model, area, observed_at FROM outcomes WHERE id=?',
                                       (outcome_id,)).fetchone()
            if outcome is None:
                return False
            if observed_at < datetime.fromisoformat(outcome[2]):
                raise ValueError('Evidence cannot precede its outcome.')
            evidence = replace(prototype, model=outcome[0], area=outcome[1])
            self._db.execute('INSERT INTO evidence VALUES (?, ?, ?, ?, ?, ?, ?)',
                             (evidence.id, evidence.model, evidence.area, evidence.source, evidence.value,
                              evidence.uncertainty, evidence.observed_at.isoformat()))
        return True

    def estimate(self, model: str, area: str, *, now: datetime, half_life: timedelta,
                 source_weights: Mapping[str, float] | None = None) -> ModelEstimate | None:
        """Combine observations, retaining their attribution and disagreement."""
        now = _instant(now)
        seconds = half_life.total_seconds()
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('Evidence half-life must be positive and finite.')
        source_weights = dict(source_weights or {})
        if any(not isinstance(key, str) or not key or isinstance(value, bool)
               or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
               for key, value in source_weights.items()):
            raise ValueError('Source weights must be finite nonnegative numbers keyed by source.')
        items = tuple(item for item in self.evidence(model, area) if item.observed_at <= now)
        ages = tuple(2 ** (-(now - item.observed_at).total_seconds() / seconds) for item in items)
        weights = tuple(source_weights.get(item.source, 1) * (1 - item.uncertainty) * age
                        for item, age in zip(items, ages))
        total = sum(weights)
        if total == 0:
            return None
        value = sum(weight * item.value for item, weight in zip(items, weights)) / total
        uncertainty = sum(weight * max(1 - (1 - item.uncertainty) * age, abs(item.value - value))
                          for item, weight, age in zip(items, weights, ages)) / total
        return ModelEstimate(value, uncertainty, items)
