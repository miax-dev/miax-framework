"""Compatibility import; use miax.providers.ollama for new code."""

from .providers.ollama import OllamaProvider

__all__ = ["OllamaProvider"]
