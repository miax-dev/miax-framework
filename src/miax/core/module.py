"""Modules: units of capability that declare the contracts they provide and consume."""

from collections.abc import Awaitable, Callable, Sequence
import inspect

from miax.identity import Identity

from .registry import ContractRegistry, CoreError, Registration


class ModuleContext:
    """A module's view of Core while active. Registrations end when the module stops."""

    def __init__(self, registry: ContractRegistry, module_id: str):
        self._registry, self.module_id = registry, module_id

    @property
    def identity(self) -> Identity:
        """The module's ID as an Identity, for engines that take one (for example as an event origin)."""
        return Identity(self.module_id)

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
    contract in ``provides`` through the context. ``in_use`` reports work that
    must finish before this instance can be replaced; the default is idle.
    The host-chosen ``id`` is the module's only identifier; ``ModuleContext.identity``
    wraps it as an Identity.
    """

    id: str = ''
    version: str = '0'
    provides: Sequence[str] = ()
    requires: Sequence[str] = ()
    uses: Sequence[str] = ()

    async def start(self, context: ModuleContext) -> None:
        pass

    async def stop(self) -> None:
        pass

    def in_use(self) -> bool:
        """True while this instance has work that must finish before replacement."""
        return False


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

    def __init__(self, id: str, *, version: str = '0',
                 provides: Sequence[str] = (), requires: Sequence[str] = (), uses: Sequence[str] = (),
                 start: Callable[[ModuleContext], object | Awaitable[object]] | None = None,
                 stop: Callable[[], object | Awaitable[object]] | None = None,
                 in_use: Callable[[], object | Awaitable[object]] | None = None):
        self.id, self.version = id, version
        self.provides, self.requires, self.uses = tuple(provides), tuple(requires), tuple(uses)
        self._start, self._stop, self._in_use = start, stop, in_use

    async def start(self, context: ModuleContext) -> None:
        provided = await call(self._start, context)
        for contract, implementation in dict(provided or {}).items():
            context.provide(contract, implementation)

    async def stop(self) -> None:
        await call(self._stop)

    def in_use(self) -> bool | Awaitable[bool]:
        if self._in_use is None:
            return False
        return self._in_use()
