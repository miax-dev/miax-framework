"""The Tool Engine as a MIAX module.

Tools reach the engine two ways. Plugins are standalone tool providers the Tool
Engine owns, such as file or web tools; they are not modules. Modules that own
state expose their own tools by contributing ``TOOL_PROVIDER``; the engine adds
them while the module runs. The module manager only routes that contribution.
"""

import inspect
import logging
from collections.abc import Iterable

from ..core.module import Module, ModuleContext
from .engine import TOOL_ENGINE, TOOL_PROVIDER, ToolEngine, ToolError, ToolProvider

log = logging.getLogger(__name__)


class ToolEngineModule(Module):
    id = 'miax.tools'
    version = '1'
    provides = (TOOL_ENGINE,)

    def __init__(self, engine: ToolEngine | None = None, *, plugins: Iterable[ToolProvider] = ()):
        self.engine = engine or ToolEngine()
        self._plugins: list[ToolProvider] = list(plugins)
        self._contributed: dict[str, tuple[ToolProvider, str]] = {}
        self._running = False

    @property
    def plugins(self) -> tuple[ToolProvider, ...]:
        return tuple(self._plugins)

    def add_plugin(self, plugin: ToolProvider) -> None:
        """Plug in a standalone tool provider. It is registered now if the engine is running."""
        if plugin in self._plugins:
            return
        self._plugins.append(plugin)
        if self._running:
            self._add(plugin, 'plugin')

    async def remove_plugin(self, plugin: ToolProvider) -> None:
        """Unplug a tool provider and close it."""
        if plugin not in self._plugins:
            return
        self._plugins.remove(plugin)
        self.engine.remove_provider(plugin)
        await _close(plugin)

    async def start(self, context: ModuleContext) -> None:
        self.engine.open()
        self._running = True
        for plugin in self._plugins:
            self._add(plugin, 'plugin')
        context.subscribe(TOOL_PROVIDER, self._contributed_added, self._contributed_removed)
        context.provide(TOOL_ENGINE, self.engine)

    async def prepare_stop(self) -> None:
        await self.engine.aclose()

    async def stop(self) -> None:
        await self.engine.aclose()
        self._running = False
        self._contributed.clear()
        for provider in self.engine.providers:
            self.engine.remove_provider(provider)
        for failure in self.engine.provider_failures:
            self.engine.remove_provider(failure.provider)
        for plugin in self._plugins:
            try:
                await _close(plugin)
            except Exception:
                log.exception('Tool plugin %s did not close cleanly', getattr(plugin, 'id', plugin),
                              extra={'event': 'tool.plugin_close_failed'})

    def _contributed_added(self, item) -> None:
        provider, owner = item.implementation, item.owner
        provider_id = getattr(provider, 'id', None)
        previous = self._contributed.get(provider_id)
        if previous is not None and previous[0] is not provider:
            if previous[1] != owner:
                self._add(provider, owner)  # Records the conflict; the id stays with its owner.
                return
            # The owner is being replaced: its successor registers before the old instance retires.
            self.engine.remove_provider(previous[0])
        self._contributed[provider_id] = (provider, owner)
        self._add(provider, owner)

    def _contributed_removed(self, item) -> None:
        provider = item.implementation
        provider_id = getattr(provider, 'id', None)
        if self._contributed.get(provider_id, (None,))[0] is provider:
            del self._contributed[provider_id]
        self.engine.remove_provider(provider)

    def _add(self, provider: ToolProvider, source: str) -> None:
        try:
            self.engine.add_provider(provider)
        except ToolError as error:
            log.error('Tool provider registration failed (%s): %s', source, error,
                      extra={'event': 'tool.registration_failed', 'attributes': {'source': source, 'code': error.code}})


async def _close(plugin: object) -> None:
    close = getattr(plugin, 'aclose', None)
    if close is not None:
        result = close()
        if inspect.isawaitable(result):
            await result
