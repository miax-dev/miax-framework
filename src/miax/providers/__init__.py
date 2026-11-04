"""Text-chat provider contracts and protocol-specific implementations."""

from .base import ChatProvider, ModelConnection
from .errors import ProviderError

__all__ = ["ChatProvider", "ModelConnection", "ProviderError"]
