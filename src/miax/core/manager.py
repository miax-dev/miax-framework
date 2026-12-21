"""Module manager: the module table and its lifecycle.

Core constructs one manager with the contract registry. The host adds, starts,
stops, and replaces modules here. The manager uses the registry and does not
replace it. It is not a module. Package loading is not implemented. Replacing
an idle module starts the new instance before the current one is unloaded.

When an Event Engine is provided under ``miax.event/1`` or attached by the
host, the manager publishes module state changes as ``miax.core.module.state/1``.
A failed publication is logged and never affects the lifecycle.
"""

from dataclasses import dataclass
from contextlib import contextmanager
import logging

from miax.identity import Identity
from miax.observe import span

from .module import ModuleContext, call
from .registry import ContractRegistry, CoreError, Registration, Subscription, validate_contract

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
        self._busy = False
        self.state = 'stopped'
        registry.subscribe(EVENT_ENGINE, self._event_engine_added, self._event_engine_removed, owner=MANAGER)

    def add(self, module) -> None:
        self._require_editable()
        identifier = self._validate_module(module)
        if identifier in self._entries:
            raise CoreError('module_exists', f'Module {identifier} is already added.')
        self._entries[identifier] = _Entry(module)

    def _validate_module(self, module) -> str:
        identifier = getattr(module, 'id', '')
        if not isinstance(identifier, str) or not identifier:
            raise CoreError('invalid_module', 'A module needs a non-empty ID.')
        for contract in (*module.provides, *module.requires, *getattr(module, 'uses', ())):
            validate_contract(contract)
        return identifier

    def remove(self, identifier: str) -> None:
        """Remove an inactive module; stopping it is an explicit operation."""
        self._require_editable()
        if identifier in self._started:
            raise CoreError('module_active', f'Stop module {identifier} before removing it.')
        del self._entries[identifier]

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
        with self._operation():
            if self.state != 'stopped':
                raise CoreError('core_active', 'The module manager is already running.')
            order = self.order()
            self.state = 'starting'
            for entry in self._entries.values():
                entry.state, entry.error = 'inactive', None
            try:
                for identifier in order:
                    await self._start_entry(identifier)
            except BaseException as error:
                try:
                    await self._stop_all()
                except Exception:  # noqa: BLE001 - the start failure is the primary error
                    log.exception('Cleanup after failed start also failed', extra={'event': 'core.cleanup_failed'})
                raise
            self.state = 'ready'

    async def stop(self) -> None:
        """Stop in reverse order, attempting every module and reporting the first failure."""
        with self._operation():
            await self._stop_all()

    async def start_module(self, identifier: str) -> None:
        """Start one registered module without changing other modules."""
        with self._operation():
            self._require_ready()
            await self._start_entry(identifier)

    async def stop_module(self, identifier: str) -> None:
        """Stop one module without stopping its consumers."""
        with self._operation():
            self._require_ready()
            entry = self._entries[identifier]
            if identifier not in self._started:
                raise CoreError('module_inactive', f'Module {identifier} is not active.')
            await call(getattr(entry.module, 'prepare_stop', None))
            await self._stop_entry(identifier)

    async def restart_module(self, identifier: str, replacement=None) -> None:
        """Stop and start one module, optionally using an explicit new instance."""
        with self._operation():
            self._require_ready()
            entry = self._entries[identifier]
            if identifier not in self._started:
                raise CoreError('module_inactive', f'Module {identifier} is not active.')
            if replacement is not None and self._validate_module(replacement) != identifier:
                raise CoreError('invalid_module', 'A replacement must have the same module ID.')
            await call(getattr(entry.module, 'prepare_stop', None))
            await self._stop_entry(identifier)
            if replacement is not None:
                entry.module = replacement
            await self._start_entry(identifier)

    async def replace_module(self, identifier: str, replacement) -> None:
        """Start ``replacement``, then unload the current instance of the same contract.

        The replacement uses the same module ID and provides the same contracts.
        It is started while the current instance is still registered, so ``first()``
        keeps returning the current implementation until the successor has started.
        A failed start withdraws only what the successor registered and leaves the
        current instance in place. A module whose ``in_use()`` is true raises
        ``CoreError('module_busy')`` before the successor starts; the caller retries
        when it is idle. Consumers are not stopped. If stopping the previous
        instance fails, the successor is already current.
        """
        with self._operation():
            self._require_ready()
            entry = self._entries[identifier]
            if identifier not in self._started:
                raise CoreError('module_inactive', f'Module {identifier} is not active.')
            current = entry.module
            if replacement is current:
                raise CoreError('invalid_module', 'A replacement must be a different instance.')
            if self._validate_module(replacement) != identifier:
                raise CoreError('invalid_module', 'A replacement must have the same module ID.')
            if set(replacement.provides) != set(current.provides):
                raise CoreError('invalid_module', 'A replacement must provide the same contracts.')
            if await self._in_use(current):
                raise CoreError('module_busy', f'Module {identifier} is in use; retry when it is idle.')
            # Remember the current instance so a failed start cannot withdraw it.
            prior_registrations, prior_subscriptions = self._registry.owned(identifier)
            kept_registrations, kept_subscriptions = set(prior_registrations), set(prior_subscriptions)
            with span('module.replace', logger=log, module=identifier, version=replacement.version,
                      previous_version=current.version):
                try:
                    await self._start_instance(identifier, replacement, kept_registrations)
                except BaseException:
                    self._release_added(identifier, kept_registrations, kept_subscriptions)
                    raise
                entry.module = replacement
                entry.error = None
                self._retire(prior_registrations, prior_subscriptions)
                await call(getattr(current, 'prepare_stop', None))
                await current.stop()

    async def _start_instance(self, identifier: str, module, prior_registrations: set[Registration]) -> None:
        for contract in module.requires:
            if not self._registry.registrations(contract):
                raise CoreError('missing_dependency', f'No active provider for {contract}.')
        await module.start(ModuleContext(self._registry, identifier))
        registrations, _subscriptions = self._registry.owned(identifier)
        provided = {item.contract for item in registrations if item not in prior_registrations}
        missing = [contract for contract in module.provides if contract not in provided]
        if missing:
            raise CoreError('contract_not_provided', f'{identifier} did not provide {", ".join(missing)}.')

    def _release_added(self, identifier: str, kept_registrations: set[Registration],
                       kept_subscriptions: set[Subscription]) -> None:
        registrations, subscriptions = self._registry.owned(identifier)
        for subscription in subscriptions:
            if subscription not in kept_subscriptions:
                self._registry.unsubscribe(subscription)
        for registration in reversed(registrations):
            if registration not in kept_registrations:
                self._registry.withdraw(registration)

    def _retire(self, registrations, subscriptions) -> None:
        for subscription in subscriptions:
            self._registry.unsubscribe(subscription)
        for registration in reversed(tuple(registrations)):
            self._registry.withdraw(registration)

    async def _in_use(self, module) -> bool:
        probe = getattr(module, 'in_use', None)
        if probe is None:
            return False
        return bool(await call(probe))

    async def _start_entry(self, identifier: str) -> None:
        entry = self._entries[identifier]
        if identifier in self._started:
            raise CoreError('module_active', f'Module {identifier} is already active.')
        module = entry.module
        entry.error = None
        self._set(identifier, 'starting')
        try:
            with span('module.start', logger=log, module=identifier, version=module.version):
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
            self._release(identifier)
            raise
        self._set(identifier, 'active')
        self._started.append(identifier)

    async def _stop_all(self) -> None:
        if self.state == 'stopped' and not self._started:
            return
        self.state = 'stopping'
        # Drain consumers before any provider resources are released.
        for identifier in reversed(self._started):
            await call(getattr(self._entries[identifier].module, 'prepare_stop', None))
        failure: BaseException | None = None
        for identifier in reversed(tuple(self._started)):
            try:
                await self._stop_entry(identifier)
            except Exception as error:  # noqa: BLE001 - re-raised after the remaining modules stop
                # The module.stop record already holds the error.
                failure = failure or error
        if not self._started:
            self.state = 'stopped'
        if failure is not None:
            raise failure

    async def _stop_entry(self, identifier: str) -> None:
        entry = self._entries[identifier]
        self._set(identifier, 'stopping')
        self._release(identifier)
        try:
            with span('module.stop', logger=log, module=identifier):
                await entry.module.stop()
        except BaseException as error:
            self._set(identifier, 'failed', str(error) or type(error).__name__)
            raise
        self._started.remove(identifier)
        self._set(identifier, 'stopped')

    def _require_editable(self) -> None:
        if self._busy or self.state not in ('stopped', 'ready'):
            raise CoreError('lifecycle_busy', 'A module lifecycle operation is in progress.')

    def _require_ready(self) -> None:
        if self.state != 'ready':
            raise CoreError('core_inactive', 'Start the module manager before changing running modules.')

    @contextmanager
    def _operation(self):
        if self._busy:
            raise CoreError('lifecycle_busy', 'A module lifecycle operation is in progress.')
        self._busy = True
        try:
            yield
        finally:
            self._busy = False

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
                log.exception('Could not publish the state of module %s', identifier,
                              extra={'event': 'module.state_event_failed'})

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
