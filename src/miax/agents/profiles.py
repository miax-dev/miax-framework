"""Agent profiles: what an agent is, not what it is doing."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from typing import Any

from miax.context import WindowBudget
from miax.context.records import new_id
from miax.neural.providers.capabilities import SettingValue


class AgentError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ModelChoice:
    connection: str
    model: str
    settings: Mapping[str, SettingValue] = field(default_factory=dict)


@dataclass(frozen=True)
class AdvisoryLimits:
    """Limits that pause an agent and ask its supervisor; they never stop it.

    ``max_depth`` counts levels of descendants this agent may create below itself.
    ``max_steps`` counts model calls in one turn; ``max_tokens`` estimated tokens over the agent's life.
    """

    max_depth: int | None = None
    max_children: int | None = None
    max_steps: int | None = 24
    max_tokens: int | None = None


@dataclass(frozen=True)
class ContextPolicy:
    kind: str = 'task'
    budget: WindowBudget = WindowBudget()
    recall: bool = True
    topic_index: bool = True
    memories: bool = True


@dataclass(frozen=True)
class AgentProfile:
    id: str
    name: str
    instructions: str
    model: ModelChoice
    description: str = ''
    # Glob patterns over tool names (or ``provider:name``); None offers every tool.
    tools: tuple[str, ...] | None = None
    context: ContextPolicy = ContextPolicy()
    limits: AdvisoryLimits = AdvisoryLimits()
    can_spawn: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def allows(self, name: str, provider: str | None = None) -> bool:
        if self.tools is None:
            return True
        return any(fnmatchcase(name, pattern) or (provider and fnmatchcase(f'{provider}:{name}', pattern))
                   for pattern in self.tools)


class ProfileRegistry:
    def __init__(self, profiles: tuple[AgentProfile, ...] = ()):
        self._profiles: dict[str, AgentProfile] = {}
        for profile in profiles:
            self.add(profile)

    def add(self, profile: AgentProfile) -> AgentProfile:
        if not profile.id or not profile.instructions:
            raise AgentError('invalid_profile', 'A profile needs an id and instructions.')
        self._profiles[profile.id] = profile
        return profile

    def remove(self, profile_id: str) -> None:
        self._profiles.pop(profile_id, None)

    def get(self, profile_id: str) -> AgentProfile:
        if profile_id not in self._profiles:
            raise AgentError('unknown_profile', f'Unknown agent profile {profile_id}.')
        return self._profiles[profile_id]

    def profiles(self) -> tuple[AgentProfile, ...]:
        return tuple(self._profiles.values())

    def ad_hoc(self, name: str, instructions: str, *, base: str | AgentProfile | None = None,
               **changes) -> AgentProfile:
        """Define a profile at runtime, inheriting the model and policies of ``base``."""
        template = self.get(base) if isinstance(base, str) else base
        if template is None:
            if 'model' not in changes:
                raise AgentError('invalid_profile', 'An ad-hoc profile needs a base profile or a model.')
            template = AgentProfile('adhoc', name, instructions, changes['model'])
        return self.add(replace(template, id=f'adhoc:{new_id()}', name=name, instructions=instructions,
                                **changes))
