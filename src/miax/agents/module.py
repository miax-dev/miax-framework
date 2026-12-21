"""The agent runtime as a MIAX module."""

from collections.abc import Callable

from miax.context import CONTEXT_SERVICE, ContextService
from miax.core.module import Module, ModuleContext
from miax.event import EVENT_ENGINE
from miax.neural import NEURAL_ENGINE, NeuralEngine
from miax.tools import TOOL_ENGINE, TOOL_PROVIDER

from .runtime import AGENT_RUNTIME, AgentRuntime

RuntimeFactory = Callable[[NeuralEngine, ContextService], AgentRuntime]


class AgentRuntimeModule(Module):
    """Builds the runtime from the active Neural Engine and context service each time it starts."""

    id = 'miax.agents'
    version = '1'
    provides = (AGENT_RUNTIME, TOOL_PROVIDER)
    requires = (NEURAL_ENGINE, CONTEXT_SERVICE)
    uses = (EVENT_ENGINE, TOOL_ENGINE)

    def __init__(self, factory: RuntimeFactory):
        self.factory = factory
        self.runtime: AgentRuntime | None = None

    async def start(self, context: ModuleContext) -> None:
        runtime = self.factory(context.require(NEURAL_ENGINE), context.require(CONTEXT_SERVICE))
        if runtime.events is None:
            runtime.events = context.optional(EVENT_ENGINE)
        if runtime.tools is None:
            runtime.tools = context.optional(TOOL_ENGINE)
        await runtime.open()
        self.runtime = runtime
        context.provide(AGENT_RUNTIME, runtime)
        context.provide(TOOL_PROVIDER, runtime.tool_provider)

    def in_use(self) -> bool:
        """Running agents belong to this runtime and would be lost by a swap."""
        return self.runtime is not None and bool(self.runtime.agents())

    async def stop(self) -> None:
        runtime, self.runtime = self.runtime, None
        if runtime is not None:
            await runtime.close()
