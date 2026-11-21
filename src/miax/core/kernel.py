"""MIAX Core: assembles a fixed module composition.

Core constructs the contract registry, the identity registry, and the module
manager, and holds them. The host adds, starts, and stops modules on the
manager. Core does not forward those calls.
"""

from miax.identity import IdentityRegistry

from .manager import ModuleManager
from .registry import ContractRegistry


class Core:
    def __init__(self, identities: IdentityRegistry | None = None):
        self.registry = ContractRegistry()
        self.identities = identities if identities is not None else IdentityRegistry()
        self.modules = ModuleManager(self.registry, self.identities)
