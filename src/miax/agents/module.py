"""The agent runtime as a MIAX module."""

from miax.core.module import Module, ModuleContext
from miax.event import EVENT_ENGINE
from miax.tools import TOOL_ENGINE, TOOL_PROVIDER

from .runtime import AGENT_RUNTIME, AgentRuntime


class AgentRuntimeModule(Module):
    id = 'miax.agents'
    version = '1'
    provides = (AGENT_RUNTIME, TOOL_PROVIDER)
    uses = (EVENT_ENGINE, TOOL_ENGINE)

    def __init__(self, runtime: AgentRuntime):
        self.runtime = runtime

    async def start(self, context: ModuleContext) -> None:
        if self.runtime.events is None:
            self.runtime.events = context.optional(EVENT_ENGINE)
        if self.runtime.tools is None:
            self.runtime.tools = context.optional(TOOL_ENGINE)
        await self.runtime.open()
        context.provide(AGENT_RUNTIME, self.runtime)
        context.provide(TOOL_PROVIDER, self.runtime.tool_provider)

    async def stop(self) -> None:
        await self.runtime.close()
