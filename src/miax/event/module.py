"""Event Engine as a MIAX module."""

from miax.identity import Identity

from ..core.module import Module, ModuleContext
from .engine import EVENT_ENGINE, EventEngine


class EventEngineModule(Module):
    id = 'miax.event'
    version = '1'
    provides = (EVENT_ENGINE,)

    def __init__(self, engine: EventEngine, *, identity: Identity | None = None):
        self.engine, self.identity = engine, identity

    async def start(self, context: ModuleContext) -> None:
        self.engine.bind(context.identities)
        context.provide(EVENT_ENGINE, self.engine)

    async def stop(self) -> None:
        self.engine.close()
