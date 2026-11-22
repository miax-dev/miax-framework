"""Event Engine as a MIAX module."""

from ..core.module import Module, ModuleContext
from .engine import EVENT_ENGINE, EventEngine


class EventEngineModule(Module):
    id = 'miax.event'
    version = '1'
    provides = (EVENT_ENGINE,)

    def __init__(self, engine: EventEngine | None = None):
        self.engine = engine or EventEngine()

    async def start(self, context: ModuleContext) -> None:
        context.provide(EVENT_ENGINE, self.engine)

    async def stop(self) -> None:
        self.engine.close()
