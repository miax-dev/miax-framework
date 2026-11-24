"""Event Engine as a MIAX module."""

from ..core.module import Module, ModuleContext
from .engine import EVENT_ENGINE, EventEngine


class EventEngineModule(Module):
    id = 'miax.event'
    version = '1'
    provides = (EVENT_ENGINE,)

    def __init__(self, engine: EventEngine | None = None, *, close_on_stop: bool = True):
        if type(close_on_stop) is not bool:
            raise ValueError('close_on_stop must be a boolean.')
        self.engine = engine or EventEngine()
        self.close_on_stop = close_on_stop

    async def start(self, context: ModuleContext) -> None:
        context.provide(EVENT_ENGINE, self.engine)

    async def stop(self) -> None:
        if self.close_on_stop:
            self.engine.close()
