"""Modules: units of capability that declare the contracts they provide and consume."""

from collections.abc import Awaitable, Callable, Sequence
import inspect

from miax.identity import Identity, IdentityRegistry

from .registry import ContractRegistry, CoreError, Registration


class ModuleContext:
    """A module's view of Core while active. Registrations end when the module stops."""

    def __init__(self, registry: ContractRegistry, module_id: str, identities: IdentityRegistry):
        self._registry, self.module_id, self.identities = registry, module_id, identities

    def provide(self, contract: str, implementation: object) -> Registration:
        return self._registry.provide(contract, implementation, owner=self.module_id)

    def withdraw(self, registration: Registration):
        self._registry.withdraw(registration)

    def require(self, contract: str) -> object:
        implementation = self._registry.first(contract)
        if implementation is None:
            raise CoreError('missing_dependency', f'No active provider for {contract}.')
        return implementation

    def optional(self, contract: str) -> object | None:
        return self._registry.first(contract)

    def providers(self, contract: str) -> tuple[object, ...]:
        return self._registry.providers(contract)

    def subscribe(self, contract: str, added: Callable[[Registration], None],
                  removed: Callable[[Registration], None] | None = None):
        return self._registry.subscribe(contract, added, removed, owner=self.module_id)


class Module:
    """Convenience base. The module manager relies only on these attributes and methods.

    ``requires`` must have an active provider before start; ``uses`` are optional
    but still start first when some module declares them. Start registers every
    contract in ``provides`` through the context. ``identity`` is the module's
    authority in Core's registry. The module manager mints one when the host does
    not. The host-chosen ``id`` stays the composition key.
    """

    id: str = ''
    version: str = '0'
    identity: Identity | None = None
    provides: Sequence[str] = ()
    requires: Sequence[str] = ()
    uses: Sequence[str] = ()

    async def start(self, context: ModuleContext) -> None:
        pass

    async def stop(self) -> None:
        pass


async def call(function, *args):
    """Accept synchronous or asynchronous lifecycle hooks."""
    if function is None:
        return None
    result = function(*args)
    if inspect.isawaitable(result):
        return await result
    return result


class FunctionModule(Module):
    """Wrap existing resources as a module without writing a class.

    ``start`` receives the context and may return a mapping of contract ID to
    implementation; these are registered after it succeeds.
    """

    def __init__(self, id: str, *, version: str = '0', identity: Identity | None = None,
                 provides: Sequence[str] = (), requires: Sequence[str] = (), uses: Sequence[str] = (),
                 start: Callable[[ModuleContext], object | Awaitable[object]] | None = None,
                 stop: Callable[[], object | Awaitable[object]] | None = None):
        self.id, self.version, self.identity = id, version, identity
        self.provides, self.requires, self.uses = tuple(provides), tuple(requires), tuple(uses)
        self._start, self._stop = start, stop

    async def start(self, context: ModuleContext) -> None:
        provided = await call(self._start, context)
        for contract, implementation in dict(provided or {}).items():
            context.provide(contract, implementation)

    async def stop(self) -> None:
        await call(self._stop)
