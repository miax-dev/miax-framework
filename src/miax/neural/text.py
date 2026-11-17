"""Text generation as one operation, not a branch in the inference core."""

from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TypeGuard

from ..messages import Message, ToolCall, ToolSpec
from ..providers.base import ChatProvider, ModelConnection, ToolCallingProvider
from ..providers.errors import ProviderError
from ..providers.inference import (
    AppliedSetting, InferenceReceipt, ProviderReceipt, SettingValue, capture_settings, supports_inference,
)
from .request import ReceiptUpdate
from .catalog import ResolvedModel


def supports_tool_calls(provider: ChatProvider) -> TypeGuard[ToolCallingProvider]:
    """Adapter support only; the adapter must check model-level capabilities."""
    return callable(getattr(provider, 'complete_turn', None)) and callable(getattr(provider, 'stream_turn', None))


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
                   InferenceReceipt(
                       selected.connection.id, selected.connection.kind, selected.offering.provider_model,
                       selected.offering.id, selected.model.id, selected.variant.id,
                       requested_reference=selected.reference.id, allowed_providers=selected.reference.providers,
                       selection_notes=tuple(f'{item.connection_id}: {item.criterion}: {item.reason}'
                                             for item in selected.rejections),
                       requirements=tuple(selected.reference.requirements.items())))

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
        if supports_inference(provider):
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
            return
        if self.settings:
            raise ProviderError('setting_unknown', 'This adapter cannot verify the requested settings.')
        if self.tools and not supports_tool_calls(provider):
            raise ProviderError('tools_unsupported', 'The selected provider does not support tool calling.')
        if not self.stream:
            if self.tools and supports_tool_calls(provider):
                reply = await provider.complete_turn(self.messages, model=self.model, tools=self.tools)
            else:
                reply = Message('assistant', await provider.complete(self.messages, model=self.model))
            if not isinstance(reply, Message) or reply.role != 'assistant' or not isinstance(reply.content, str):
                raise ProviderError('invalid_response', 'The provider returned an unexpected response.')
            if not reply.content.strip() and not reply.tool_calls:
                raise ProviderError('empty_response', 'The model returned an empty response.')
            if reply.content:
                yield reply.content
            for call in reply.tool_calls:
                if not isinstance(call, ToolCall):
                    raise ProviderError('invalid_response', 'The provider returned an unexpected response.')
                yield call
            return
        source = (provider.stream_turn(self.messages, model=self.model, tools=self.tools)
                  if self.tools and supports_tool_calls(provider)
                  else provider.stream(self.messages, model=self.model))
        received = False
        async with aclosing(source) as items:
            async for item in items:
                if isinstance(item, ToolCall):
                    received = True
                    yield item
                elif not isinstance(item, str):
                    raise ProviderError('invalid_response', 'The provider returned an unexpected response.')
                elif item:
                    received |= bool(item.strip())
                    yield item
        if not received:
            raise ProviderError('empty_response', 'The model returned an empty response.')
