"""Caller-configured connection to a provider with operation-specific contracts."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConnection:
    id: str
    name: str
    kind: str
    provider: object
