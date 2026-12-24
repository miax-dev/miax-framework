"""Explicit, caller-owned selection from sourced model offerings."""

from dataclasses import dataclass
import math
from typing import Literal

from miax.neural.choice import ModelChoice
from miax.neural.errors import ProviderError
from miax.neural.knowledge import ModelEstimate

type CostClass = Literal['free', 'included', 'paid', 'unknown']


@dataclass(frozen=True)
class Candidate:
    choice: ModelChoice
    cost: CostClass
    features: frozenset[str]
    available: bool = False
    data_allowed: bool = False
    quota_remaining: int | None = None
    estimate: ModelEstimate | None = None
    free_router: bool = False
    reliability: ModelEstimate | None = None
    prior: float | None = None
    speed: ModelEstimate | None = None

    def __post_init__(self):
        if self.cost not in {'free', 'included', 'paid', 'unknown'}:
            raise ValueError('Unknown cost class.')
        if any(type(value) is not bool for value in (self.available, self.data_allowed, self.free_router)):
            raise ValueError('Availability, data policy and router flags must be booleans.')
        if self.prior is not None and (isinstance(self.prior, bool) or not isinstance(self.prior, (int, float))
                                       or not 0 <= self.prior <= 1):
            raise ValueError('A prior must be between 0 and 1.')
        if self.quota_remaining is not None and (type(self.quota_remaining) is not int or self.quota_remaining < 0):
            raise ValueError('Remaining quota must be a nonnegative integer or unknown.')
        for estimate in (self.estimate, self.reliability, self.speed):
            if estimate is not None and any(
                    not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)
                    or not 0 <= value <= 1 for value in (estimate.value, estimate.uncertainty)):
                raise ValueError('Estimate value and uncertainty must be between 0 and 1.')
        if self.free_router and self.cost != 'free':
            raise ValueError('A free router requires explicit free pricing evidence.')
        object.__setattr__(self, 'features', frozenset(self.features))


@dataclass(frozen=True)
class ModelRequirement:
    role: str
    area: str
    features: frozenset[str] = frozenset()
    exact: ModelChoice | None = None
    paid_approved: bool = False
    minimum_strength: float | None = None
    quota_reserve: int = 0

    def __post_init__(self):
        if not self.role or not self.area:
            raise ValueError('A requirement needs a role and task area.')
        if type(self.paid_approved) is not bool:
            raise ValueError('Paid approval must be an explicit boolean.')
        if (self.minimum_strength is not None and
                (isinstance(self.minimum_strength, bool) or not isinstance(self.minimum_strength, (int, float))
                 or not 0 <= self.minimum_strength <= 1)):
            raise ValueError('Minimum strength must be between 0 and 1.')
        if type(self.quota_reserve) is not int or self.quota_reserve < 0:
            raise ValueError('Quota reserve must be a nonnegative integer.')
        object.__setattr__(self, 'features', frozenset(self.features))


@dataclass(frozen=True)
class Selection:
    candidate: Candidate
    role: str
    area: str
    reason: str
    provisional: bool
    pinned: bool
    switched: bool
    alternatives: tuple[Candidate, ...]


class ModelSelector:
    """Rank eligible offerings using caller-supplied evidence; never submit inference."""

    def select(self, requirement: ModelRequirement, candidates: tuple[Candidate, ...], *,
               sticky: ModelChoice | None = None) -> Selection:
        eligible = []
        for candidate in candidates:
            if not candidate.available or not candidate.data_allowed:
                continue
            if candidate.cost not in {'free', 'included'} and not requirement.paid_approved:
                continue
            if not requirement.features.issubset(candidate.features):
                continue
            if candidate.quota_remaining is not None and candidate.quota_remaining <= requirement.quota_reserve:
                continue
            if requirement.exact is not None and candidate.choice != requirement.exact:
                continue
            if requirement.minimum_strength is not None and (
                    candidate.estimate is None or candidate.estimate.value < requirement.minimum_strength):
                continue
            eligible.append(candidate)
        if not eligible:
            raise ProviderError('selection_unavailable', 'No model meets the requested eligibility requirements.')

        def rank(candidate: Candidate):
            quality = (candidate.estimate.value - candidate.estimate.uncertainty
                       if candidate.estimate is not None else -1)
            reliability = candidate.reliability
            adjustment = ((reliability.value - .5) * (1 - reliability.uncertainty) * .1
                          if reliability is not None else 0)
            speed = candidate.speed
            adjustment += (speed.value - .5) * (1 - speed.uncertainty) * .05 if speed is not None else 0
            prior = candidate.prior if candidate.estimate is None and candidate.prior is not None else -1
            return (candidate.estimate is not None, quality + adjustment, prior,
                    candidate.free_router, candidate.choice.connection, candidate.choice.model)

        eligible.sort(key=rank, reverse=True)
        pinned = requirement.exact is not None
        retained = next((candidate for candidate in eligible if candidate.choice == sticky), None)
        selected = retained if retained is not None and not pinned else eligible[0]
        alternatives = () if pinned else tuple(candidate for candidate in eligible if candidate is not selected)
        reason = ('exact choice' if pinned else 'conversation choice retained' if retained is selected
                  else 'highest quality estimate adjusted for uncertainty and observed reliability'
                  if selected.estimate is not None and selected.reliability is not None
                  else 'highest evidence estimate adjusted for uncertainty' if selected.estimate is not None
                  else 'provisional choice from quick model facts' if selected.prior is not None
                  else 'provisional choice without model evidence')
        return Selection(selected, requirement.role, requirement.area, reason, selected.estimate is None,
                         pinned, sticky is not None and selected.choice != sticky, alternatives)
