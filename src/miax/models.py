"""Model catalog metadata, independent of provider connections and execution."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelInfo:
    name: str
    size_bytes: int | None = None
