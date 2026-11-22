"""Module manager: the module table and its lifecycle.

Core constructs one manager with the contract registry. The host adds, starts,
and stops modules here. The manager uses the registry and does not replace it. It is not a module. Package loading, hot
add/remove, and module hand-over are future manager work and are not implemented.
"""

from dataclasses import dataclass
import logging

from .module import ModuleContext
from .registry import ContractRegistry, CoreError, validate_contract

log = logging.getLogger(__name__)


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
        self.state = 'stopped'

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
            entry.state = 'starting'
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
                entry.state, entry.error = 'failed', str(error) or type(error).__name__
                # A module cleans up its own failed start; stop only those that started.
                self._release(identifier)
                try:
                    await self.stop()
                except Exception:  # noqa: BLE001 - the start failure is the primary error
                    log.exception('Cleanup after failed start also failed')
                raise
            entry.state = 'active'
            self._started.append(identifier)
        self.state = 'ready'

    async def stop(self) -> None:
        """Stop in reverse order, attempting every module and reporting the first failure."""
        if self.state == 'stopped' and not self._started:
            return
        self.state = 'stopping'
        failure: BaseException | None = None
        while self._started:
            identifier = self._started.pop()
            entry = self._entries[identifier]
            entry.state = 'stopping'
            try:
                self._release(identifier)
                await entry.module.stop()
                entry.state = 'stopped'
            except Exception as error:  # noqa: BLE001 - re-raised after the remaining modules stop
                entry.state, entry.error = 'failed', str(error) or type(error).__name__
                log.exception('Module %s failed to stop', identifier)
                failure = failure or error
        self.state = 'stopped'
        if failure is not None:
            raise failure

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
