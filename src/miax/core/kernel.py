"""MIAX Core: host entry point for a fixed module composition.

Core constructs the contract registry, the identity registry, and the module
manager. The host adds, starts, and stops through Core. Those calls, and
``state``, delegate to the manager so there is one module table and one
composition state. Core does not implement module lifecycle itself.
"""

from miax.identity import IdentityRegistry

from .manager import ModuleManager
from .registry import ContractRegistry


class Core:
    def __init__(self, identities: IdentityRegistry | None = None):
        self.registry = ContractRegistry()
        self.identities = identities if identities is not None else IdentityRegistry()
        self.modules = ModuleManager(self.registry, self.identities)

    def add(self, module) -> None:
        self.modules.add(module)

    def module(self, identifier: str):
        return self.modules.module(identifier)

    async def start(self) -> None:
        await self.modules.start()

    async def stop(self) -> None:
        await self.modules.stop()

    def status(self) -> dict:
        return self.modules.status()

    @property
    def state(self) -> str:
        return self.modules.state
