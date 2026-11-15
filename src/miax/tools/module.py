"""Tool Engine and tool providers as MIAX modules."""

from ..core.module import Module, ModuleContext
from .engine import TOOL_ENGINE, TOOL_PROVIDER, ToolEngine, ToolProvider


class ToolEngineModule(Module):
    id = 'miax.tools'
    version = '1'
    provides = (TOOL_ENGINE,)

    def __init__(self, engine: ToolEngine | None = None):
        self.engine = engine or ToolEngine()

    async def start(self, context: ModuleContext) -> None:
        # Providers registered earlier are replayed; later ones are added live.
        context.subscribe(TOOL_PROVIDER, lambda item: self.engine.add_provider(item.implementation),
                          lambda item: self.engine.remove_provider(item.implementation))
        context.provide(TOOL_ENGINE, self.engine)

    async def stop(self) -> None:
        for provider in self.engine.providers:
            self.engine.remove_provider(provider)


class ToolProviderModule(Module):
    version = '1'
    provides = (TOOL_PROVIDER,)

    def __init__(self, provider: ToolProvider, *, id: str | None = None, version: str = '1'):
        self.provider, self.id, self.version = provider, id or provider.id, version

    async def start(self, context: ModuleContext) -> None:
        context.provide(TOOL_PROVIDER, self.provider)
