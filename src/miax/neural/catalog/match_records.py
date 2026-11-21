"""Model match evidence and proposal records shared by the catalog and matcher."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

type MatchVerdict = Literal['same', 'different', 'uncertain']
type MatchState = Literal['pending', 'accepted', 'rejected', 'revoked']


@dataclass(frozen=True)
class MatchEvidence:
    source: str
    excerpt: str
    observed_at: datetime

    def __post_init__(self):
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError('Match evidence needs a source locator.')
        if not isinstance(self.excerpt, str) or not self.excerpt.strip():
            raise ValueError('Match evidence needs a supporting excerpt.')
        if not isinstance(self.observed_at, datetime) or self.observed_at.utcoffset() is None:
            raise ValueError('Match evidence needs a timezone-aware observation time.')


@dataclass(frozen=True)
class MatchContext:
    source_model_id: str
    target_model_id: str
    source_snapshot: str
    target_snapshot: str


@dataclass(frozen=True)
class MatchAssessment:
    verdict: MatchVerdict
    reason: str
    evidence: tuple[MatchEvidence, ...] = ()
    inference_request_id: str | None = None
    connection_id: str | None = None
    requested_model: str | None = None
    reported_model: str | None = None

    def __post_init__(self):
        if self.verdict not in {'same', 'different', 'uncertain'}:
            raise ValueError('Unknown match verdict.')
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError('A match assessment needs a reason.')
        evidence = tuple(self.evidence)
        if any(not isinstance(item, MatchEvidence) for item in evidence):
            raise ValueError('A match assessment needs sourced evidence records.')
        if self.verdict != 'uncertain' and not evidence:
            raise ValueError('A positive or negative identity claim needs evidence.')
        object.__setattr__(self, 'evidence', evidence)


@dataclass(frozen=True)
class ModelMatch:
    id: str
    context: MatchContext
    assessment: MatchAssessment
    state: MatchState
    created_at: datetime
    reviewed_at: datetime | None = None
