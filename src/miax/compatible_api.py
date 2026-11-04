"""Compatibility import; use miax.providers.openai_compatible for new code."""

from .providers.openai_compatible import OpenAICompatibleProvider

CompatibleAPIProvider = OpenAICompatibleProvider

__all__ = ["CompatibleAPIProvider"]
