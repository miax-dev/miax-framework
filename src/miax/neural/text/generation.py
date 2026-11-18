"""Text generation as one operation, not a branch in the inference core."""

from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from copy import deepcopy
from dataclasses import dataclass, field, replace

from miax.neural.text.messages import Message, ToolCall, ToolSpec
from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import (
    AppliedSetting, InferenceReceipt, ProviderReceipt, SettingValue, capture_settings, supports_inference,
)
from miax.neural.request import ReceiptUpdate
from miax.neural.catalog.catalog import ResolvedModel
from miax.neural.operation import selection_receipt


@dataclass(frozen=True)
class TextGeneration:
    connection: ModelConnection
    model: str
    messages: Sequence[Message]
    tools: Sequence[ToolSpec] = ()
    stream: bool = True
    settings: Mapping[str, SettingValue] = field(default_factory=dict)
    selection: InferenceReceipt | None = None

    def __post_init__(self):
        object.__setattr__(self, 'messages', deepcopy(tuple(self.messages)))
        object.__setattr__(self, 'tools', deepcopy(tuple(self.tools)))
        object.__setattr__(self, 'settings', capture_settings(self.settings))

    def initial_output(self) -> Message:
        return Message('assistant', '')

    @classmethod
    def from_selection(cls, selected: ResolvedModel, messages: Sequence[Message], *,
                       tools: Sequence[ToolSpec] = (), stream: bool = True,
                       settings: Mapping[str, SettingValue] | None = None) -> 'TextGeneration':
        return cls(selected.connection, selected.offering.provider_model, messages, tools, stream, settings or {},
                   selection_receipt(selected))

    def accumulate(self, output: Message, delta: str | ToolCall) -> Message:
        if isinstance(delta, ToolCall):
            return Message('assistant', output.content, tool_calls=(*output.tool_calls, delta))
        return Message('assistant', output.content + delta, tool_calls=output.tool_calls)

    async def run(self) -> AsyncGenerator[str | ToolCall | ReceiptUpdate, None]:
        provider = self.connection.provider
        receipt = self.selection or InferenceReceipt(self.connection.id, self.connection.kind, self.model)
        receipt = replace(receipt, provider=ProviderReceipt(settings=tuple(
            AppliedSetting(name, value, None) for name, value in self.settings.items())))
        yield ReceiptUpdate(receipt)
        if not supports_inference(provider):
            raise ProviderError('capability_unsupported', 'This connection does not support text generation.')
        capabilities = await provider.capabilities(self.model)
        capabilities.check('text.generate', self.settings,
                           features=(('tools',) if self.tools else ()) + (('streaming',) if self.stream else ()))
        fixed = tuple(AppliedSetting(name, value, None, value, 'fixed')
                      for name, value in self.settings.items() if capabilities.settings[name].state == 'fixed')
        requested = {setting.name: setting for setting in (*receipt.provider.settings, *fixed)}
        sent = {name: value for name, value in self.settings.items()
                if capabilities.settings[name].state == 'configurable'}
        received = False
        async with aclosing(provider.generate(
            self.messages, model=self.model, tools=self.tools,
            settings=sent, stream=self.stream,
        )) as events:
            async for event in events:
                if isinstance(event, ProviderReceipt):
                    evidence = {**requested, **{
                        item.name: replace(item, requested=self.settings.get(item.name, item.requested))
                        for item in event.settings}}
                    yield ReceiptUpdate(replace(receipt, provider=replace(event, settings=tuple(evidence.values()))))
                elif isinstance(event, ToolCall) and self.tools:
                    received = True
                    yield event
                elif isinstance(event, str):
                    received |= bool(event.strip())
                    if event:
                        yield event
                else:
                    raise ProviderError('invalid_response', 'The provider returned an unexpected response.')
        if not received:
            raise ProviderError('empty_response', 'The model returned an empty response.')
