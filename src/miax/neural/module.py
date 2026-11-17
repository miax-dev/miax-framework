"""Neural Engine as a MIAX module."""

from collections.abc import Awaitable, Callable

from ..core.module import Module, ModuleContext, call
from .engine import NEURAL_ENGINE, NeuralEngine


class NeuralEngineModule(Module):
    id = 'miax.neural'
    version = '1'
    provides = (NEURAL_ENGINE,)

    def __init__(self, engine: NeuralEngine, *, close: Callable[[], object | Awaitable[object]] | None = None):
        self.engine, self._close = engine, close

    async def start(self, context: ModuleContext) -> None:
        context.provide(NEURAL_ENGINE, self.engine)

    async def stop(self) -> None:
        try:
            await self.engine.aclose()
        finally:
            # Shared transport resources (for example an HTTP client) close last.
            await call(self._close)
