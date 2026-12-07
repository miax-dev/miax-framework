"""MIAX Core: assembles a fixed module composition.

Core constructs the contract registry and the module manager, and holds them.
The host adds, starts, stops, and replaces modules on the manager. Core does
not forward those calls.
"""

from .manager import ModuleManager
from .registry import ContractRegistry


class Core:
    def __init__(self):
        self.registry = ContractRegistry()
        self.modules = ModuleManager(self.registry)
