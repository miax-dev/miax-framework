"""A chosen model and the adapter that lets other engines generate text with it."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import SettingValue
from miax.neural.text.generation import TextGeneration
from miax.neural.text.messages import Message, ToolSpec

from .request import RequestHandle


@dataclass(frozen=True)
class ModelChoice:
    """A model on a named connection, with the settings to use."""

    connection: str
    model: str
    settings: Mapping[str, SettingValue] = field(default_factory=dict)


class NeuralModel:
    """Text generation with one chosen model through the Neural Engine."""

    def __init__(self, engine, choice: ModelChoice):
        self.engine, self.choice = engine, choice

    def generate(self, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()) -> RequestHandle:
        connection = self.engine.connections.get(self.choice.connection)
        if connection is None:
            raise ProviderError('unknown_connection', f'Model connection {self.choice.connection} is not configured.')
        return self.engine.infer(TextGeneration(connection, self.choice.model, messages, tools,
                                                settings=self.choice.settings))
