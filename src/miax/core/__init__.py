"""MIAX Core: modules, contracts and lifecycle."""

from .kernel import Core
from .manager import MODULE_TYPE, ModuleManager
from .module import FunctionModule, Module, ModuleContext
from .registry import ContractRegistry, CoreError, Registration

__all__ = [
    'MODULE_TYPE', 'Core', 'ContractRegistry', 'CoreError', 'FunctionModule', 'Module', 'ModuleContext',
    'ModuleManager', 'Registration',
]
