"""Tool Engine and tool providers as MIAX modules."""

import logging

from ..core.module import Module, ModuleContext
from .engine import TOOL_ENGINE, TOOL_PROVIDER, ToolEngine, ToolError, ToolProvider

log = logging.getLogger(__name__)


class ToolEngineModule(Module):
    id = 'miax.tools'
    version = '1'
    provides = (TOOL_ENGINE,)

    def __init__(self, engine: ToolEngine | None = None):
        self.engine = engine or ToolEngine()

    async def start(self, context: ModuleContext) -> None:
        self.engine.open()
        def add(item):
            try:
                self.engine.add_provider(item.implementation)
            except ToolError as error:
                log.error('Tool provider registration failed (%s): %s', item.owner, error)

        context.subscribe(TOOL_PROVIDER, add,
                          lambda item: self.engine.remove_provider(item.implementation))
        context.provide(TOOL_ENGINE, self.engine)

    async def prepare_stop(self) -> None:
        await self.engine.aclose()

    async def stop(self) -> None:
        await self.engine.aclose()
        for provider in self.engine.providers:
            self.engine.remove_provider(provider)
        for failure in self.engine.provider_failures:
            self.engine.remove_provider(failure.provider)


class ToolProviderModule(Module):
    version = '1'
    provides = (TOOL_PROVIDER,)

    def __init__(self, provider: ToolProvider, *, id: str | None = None, version: str = '1'):
        self.provider, self.id, self.version = provider, id or provider.id, version

    async def start(self, context: ModuleContext) -> None:
        context.provide(TOOL_PROVIDER, self.provider)
