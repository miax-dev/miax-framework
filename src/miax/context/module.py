"""The context service as a MIAX module."""

from miax.core.module import Module, ModuleContext
from miax.event import EVENT_ENGINE, Event
from miax.identity import Identity
from miax.tools import TOOL_PROVIDER

from .consolidation import Consolidator
from .service import ContextService
from .tools import context_tools

CONTEXT_SERVICE = 'miax.context/1'
APPENDED = 'miax.context.appended/1'


class ContextServiceModule(Module):
    id = 'miax.context'
    version = '1'
    provides = (CONTEXT_SERVICE, TOOL_PROVIDER)
    uses = (EVENT_ENGINE,)

    def __init__(self, service: ContextService, *, consolidator: Consolidator | None = None, close: bool = True):
        self.service, self.consolidator, self.close = service, consolidator, close
        self._unsubscribe = None
        self.tools = context_tools(service)

    async def start(self, context: ModuleContext) -> None:
        await self.service.open()
        events = context.optional(EVENT_ENGINE)
        if events is not None:
            origin = Identity(self.id)
            events.register_type(APPENDED, registrar=origin)
            self._unsubscribe = self.service.on_append(lambda ctx, entries: events.publish(Event(APPENDED, {
                'context_id': ctx.id, 'kind': ctx.kind, 'first': entries[0].seq, 'last': entries[-1].seq,
                'roles': sorted({item.role for item in entries})}, origin)) if entries else None)
        if self.consolidator:
            self.consolidator.start()
        context.provide(CONTEXT_SERVICE, self.service)
        context.provide(TOOL_PROVIDER, self.tools)

    async def stop(self) -> None:
        if self._unsubscribe:
            self._unsubscribe()
        if self.consolidator:
            await self.consolidator.stop()
        if self.close:
            await self.service.close()
