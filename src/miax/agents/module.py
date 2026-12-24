"""Delegated agents as a MIAX module."""

from collections.abc import Callable, Iterable

from miax.core.module import Module, ModuleContext
from miax.tasks import TASK_ENGINE
from miax.tools import TOOL_PROVIDER

from .adapters import Agent
from .delegation import AGENTS, Agents
from .tools import agent_tools

type AgentFactory = Callable[[ModuleContext], Iterable[Agent]]


class AgentsModule(Module):
    """Provides ``Agents`` and its tools. ``agents`` lists the agents, or builds them when the module starts."""

    id = 'miax.agents'
    version = '1'
    provides = (AGENTS, TOOL_PROVIDER)
    requires = (TASK_ENGINE,)

    def __init__(self, agents: Iterable[Agent] | AgentFactory = (), *, requires_approval=None):
        self.factory = agents if callable(agents) else (lambda _context, items=tuple(agents): items)
        self.requires_approval = requires_approval
        self.agents: Agents | None = None

    async def start(self, context: ModuleContext) -> None:
        agents = Agents(context.require(TASK_ENGINE), self.factory(context), requires_approval=self.requires_approval)
        self.agents = agents
        context.provide(AGENTS, agents)
        context.provide(TOOL_PROVIDER, agent_tools(agents))

    def in_use(self) -> bool:
        """Running delegations would be lost by a swap."""
        return self.agents is not None and bool(self.agents.delegations(running=True))

    async def stop(self) -> None:
        agents, self.agents = self.agents, None
        if agents is not None:
            await agents.close()
