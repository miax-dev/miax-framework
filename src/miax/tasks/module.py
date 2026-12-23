"""The Task Engine as a MIAX module."""

from miax.core.module import Module, ModuleContext
from miax.event import EVENT_ENGINE

from .engine import TASK_ENGINE, TaskEngine


class TaskEngineModule(Module):
    id = 'miax.tasks'
    version = '1'
    provides = (TASK_ENGINE,)
    uses = (EVENT_ENGINE,)

    def __init__(self, engine: TaskEngine | None = None):
        self.engine = engine or TaskEngine()
        self.running = False

    async def start(self, context: ModuleContext) -> None:
        events = context.optional(EVENT_ENGINE)
        if events is not None:
            self.engine.attach_events(events)
        self.engine.open()
        self.running = True
        context.provide(TASK_ENGINE, self.engine)

    def in_use(self) -> bool:
        """Consumers hold this engine and the work in it, so it is replaced by restarting, not swapped."""
        return self.running

    async def stop(self) -> None:
        self.running = False
        try:
            await self.engine.close()
        finally:
            self.engine.detach_events()
