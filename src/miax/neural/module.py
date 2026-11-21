"""Neural Engine as a MIAX module."""

from collections.abc import Awaitable, Callable

from miax.identity import Identity

from ..core.module import Module, ModuleContext, call
from .engine import NEURAL_ENGINE, NeuralEngine


class NeuralEngineModule(Module):
    id = 'miax.neural'
    version = '1'
    provides = (NEURAL_ENGINE,)

    def __init__(self, engine: NeuralEngine, *, identity: Identity | None = None,
                 close: Callable[[], object | Awaitable[object]] | None = None):
        self.engine, self.identity, self._close = engine, identity, close

    async def start(self, context: ModuleContext) -> None:
        self.engine.bind(context.identities, self.identity)
        context.provide(NEURAL_ENGINE, self.engine)

    async def stop(self) -> None:
        try:
            await self.engine.aclose()
        finally:
            # Shared transport resources (for example an HTTP client) close last.
            await call(self._close)
