"""MIAX Core: modules, contracts and lifecycle."""

from .kernel import Core
from .manager import ModuleManager
from .module import FunctionModule, Module, ModuleContext
from .registry import ContractRegistry, CoreError, Registration

__all__ = [
    'Core', 'ContractRegistry', 'CoreError', 'FunctionModule', 'Module', 'ModuleContext',
    'ModuleManager', 'Registration',
]
