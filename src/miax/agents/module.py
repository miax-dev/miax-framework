"""The agent runtime as a MIAX module."""

from miax.core.module import Module, ModuleContext
from miax.event import EVENT_ENGINE

from .runtime import AGENT_RUNTIME, AgentRuntime


class AgentRuntimeModule(Module):
    id = 'miax.agents'
    version = '1'
    provides = (AGENT_RUNTIME,)
    uses = (EVENT_ENGINE,)

    def __init__(self, runtime: AgentRuntime):
        self.runtime = runtime

    async def start(self, context: ModuleContext) -> None:
        if self.runtime.events is None:
            self.runtime.events = context.optional(EVENT_ENGINE)
        await self.runtime.open()
        context.provide(AGENT_RUNTIME, self.runtime)

    async def stop(self) -> None:
        await self.runtime.close()
