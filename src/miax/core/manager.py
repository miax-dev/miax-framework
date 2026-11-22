"""Module manager: the module table and its lifecycle.

Core constructs one manager with the contract registry. The host adds, starts,
and stops modules here. The manager uses the registry and does not replace it. It is not a module. Package loading, hot
add/remove, and module hand-over are future manager work and are not implemented.

When an Event Engine is provided under ``miax.event/1`` or attached by the
host, the manager publishes module state changes as ``miax.core.module.state/1``.
A failed publication is logged and never affects the lifecycle.
"""

from dataclasses import dataclass
import logging

from miax.identity import Identity

from .module import ModuleContext, call
from .registry import ContractRegistry, CoreError, Registration, validate_contract

log = logging.getLogger(__name__)

EVENT_ENGINE = 'miax.event/1'
MODULE_STATE = 'miax.core.module.state/1'
MANAGER = 'miax.core.modules'


@dataclass
class _Entry:
    module: object
    state: str = 'inactive'
    error: str | None = None


class ModuleManager:
    """Owns module entries, composition state, and dependency-ordered activation."""

    def __init__(self, registry: ContractRegistry):
        self._registry = registry
        self._entries: dict[str, _Entry] = {}
        self._started: list[str] = []
        self._events: list[object] = []
        self._attached_events: list[object] = []
        self.state = 'stopped'
        registry.subscribe(EVENT_ENGINE, self._event_engine_added, self._event_engine_removed, owner=MANAGER)

    def add(self, module) -> None:
        identifier = getattr(module, 'id', '')
        if not isinstance(identifier, str) or not identifier:
            raise CoreError('invalid_module', 'A module needs a non-empty ID.')
        if identifier in self._entries:
            raise CoreError('module_exists', f'Module {identifier} is already added.')
        if self.state != 'stopped':
            raise CoreError('core_active', 'Add modules before starting the module manager.')
        for contract in (*module.provides, *module.requires, *getattr(module, 'uses', ())):
            validate_contract(contract)
        self._entries[identifier] = _Entry(module)

    def module(self, identifier: str):
        return self._entries[identifier].module

    def attach_event_engine(self, engine) -> None:
        """Publish subsequent state changes to a host-owned Event Engine."""
        engine.register_type(MODULE_STATE, registrar=Identity(MANAGER))
        if not any(item is engine for item in self._attached_events):
            self._attached_events.append(engine)

    def detach_event_engine(self, engine) -> None:
        """Stop publishing to the host-attached engine; do not close it."""
        self._attached_events = [item for item in self._attached_events if item is not engine]

    def order(self) -> list[str]:
        """Providers start before consumers; ties keep insertion order."""
        providers: dict[str, list[str]] = {}
        for identifier, entry in self._entries.items():
            for contract in entry.module.provides:
                providers.setdefault(contract, []).append(identifier)
        dependencies: dict[str, set[str]] = {}
        for identifier, entry in self._entries.items():
            needed = set()
            for contract in entry.module.requires:
                if contract not in providers:
                    raise CoreError('missing_dependency', f'{identifier} requires {contract}, which no module provides.')
                needed.update(providers[contract])
            for contract in getattr(entry.module, 'uses', ()):
                needed.update(providers.get(contract, ()))
            needed.discard(identifier)
            dependencies[identifier] = needed
        ordered: list[str] = []
        remaining = list(self._entries)
        while remaining:
            ready = next((item for item in remaining if dependencies[item] <= set(ordered)), None)
            if ready is None:
                raise CoreError('dependency_cycle', 'Module dependencies form a cycle: ' + ', '.join(remaining) + '.')
            ordered.append(ready)
            remaining.remove(ready)
        return ordered

    async def start(self) -> None:
        if self.state != 'stopped':
            raise CoreError('core_active', 'The module manager is already running.')
        order = self.order()
        self.state = 'starting'
        for entry in self._entries.values():
            entry.state, entry.error = 'inactive', None
        for identifier in order:
            entry = self._entries[identifier]
            module = entry.module
            self._set(identifier, 'starting')
            try:
                for contract in module.requires:
                    if not self._registry.registrations(contract):
                        raise CoreError('missing_dependency', f'No active provider for {contract}.')
                await module.start(ModuleContext(self._registry, identifier))
                registered = {item.contract for item in self._registry.owned(identifier)[0]}
                missing = [contract for contract in module.provides if contract not in registered]
                if missing:
                    raise CoreError('contract_not_provided', f'{identifier} did not provide {", ".join(missing)}.')
            except BaseException as error:
                self._set(identifier, 'failed', str(error) or type(error).__name__)
                # A module cleans up its own failed start; stop only those that started.
                self._release(identifier)
                try:
                    await self.stop()
                except Exception:  # noqa: BLE001 - the start failure is the primary error
                    log.exception('Cleanup after failed start also failed')
                raise
            self._set(identifier, 'active')
            self._started.append(identifier)
        self.state = 'ready'

    async def stop(self) -> None:
        """Stop in reverse order, attempting every module and reporting the first failure."""
        if self.state == 'stopped' and not self._started:
            return
        self.state = 'stopping'
        # Drain consumers before any provider resources are released.
        for identifier in reversed(self._started):
            await call(getattr(self._entries[identifier].module, 'prepare_stop', None))
        failure: BaseException | None = None
        while self._started:
            identifier = self._started.pop()
            entry = self._entries[identifier]
            self._set(identifier, 'stopping')
            try:
                self._release(identifier)
                await entry.module.stop()
                self._set(identifier, 'stopped')
            except Exception as error:  # noqa: BLE001 - re-raised after the remaining modules stop
                self._set(identifier, 'failed', str(error) or type(error).__name__)
                log.exception('Module %s failed to stop', identifier)
                failure = failure or error
        self.state = 'stopped'
        if failure is not None:
            raise failure

    def _set(self, identifier: str, state: str, error: str | None = None) -> None:
        entry = self._entries[identifier]
        entry.state = state
        if error is not None:
            entry.error = error
        if not self._events and not self._attached_events:
            return
        from miax.event.engine import Event
        event = Event(MODULE_STATE, {'module': identifier, 'state': state, 'error': error}, Identity(MANAGER))
        engines = []
        for engine in (*self._attached_events, *self._events):
            if not any(item is engine for item in engines):
                engines.append(engine)
        for engine in engines:
            try:
                engine.publish(event)
            except Exception:  # noqa: BLE001 - events report the lifecycle; they never change it
                log.exception('Could not publish the state of module %s', identifier)

    def _event_engine_added(self, registration: Registration) -> None:
        registration.implementation.register_type(MODULE_STATE, registrar=Identity(MANAGER))
        self._events.append(registration.implementation)

    def _event_engine_removed(self, registration: Registration) -> None:
        if registration.implementation in self._events:
            self._events.remove(registration.implementation)

    def _release(self, identifier: str):
        registrations, subscriptions = self._registry.owned(identifier)
        for subscription in subscriptions:
            self._registry.unsubscribe(subscription)
        for registration in reversed(registrations):
            self._registry.withdraw(registration)

    def status(self) -> dict:
        modules = {}
        for identifier, entry in self._entries.items():
            item = {'state': entry.state, 'version': entry.module.version,
                    'provides': list(entry.module.provides)}
            if entry.error:
                item['error'] = entry.error
            modules[identifier] = item
        return {'state': self.state, 'modules': modules}
