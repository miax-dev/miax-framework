"""Caller-owned, attributed model evidence and time-weighted estimates."""

from collections.abc import Mapping
from dataclasses import dataclass, field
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
