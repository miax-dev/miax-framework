"""Discover installed local models and generate using an explicit selection."""

from collections.abc import Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, replace
import json

import httpx

from ..messages import Message, ToolCall, ToolSpec
from ..models import ModelInfo
from .errors import ProviderError
from .inference import (
    AppliedSetting, Capabilities, ProviderModel, ProviderReceipt, SettingCapability,
    SettingValue, Usage, optional_text, token_count, validate_text_settings,
)
from .wire import ollama_message, tool_call, tool_definitions
from .vectors import embedding_vectors, vector_settings


def _is_remote(details: dict) -> bool:
    name = str(details.get("name", "")).lower()
    return bool(details.get("remote_host") or details.get("remote_model")) or name.endswith((":cloud", "-cloud"))


@dataclass(frozen=True)
class OllamaProvider:
    client: httpx.AsyncClient
    base_url: str = ""

    async def _request(self, path: str, payload: dict | None = None) -> dict:
        url = self.base_url.rstrip("/") + path if self.base_url else path
        try:
            if payload is None:
                response = await self.client.get(url, timeout=3)
            else:
                response = await self.client.post(url, json=payload, timeout=120 if path in {"/api/chat", "/api/embed"} else 3)
        except httpx.TimeoutException as error:
            raise ProviderError("provider_timeout", "Ollama did not respond before the deadline.") from error
        except httpx.RequestError as error:
            raise ProviderError("provider_unavailable", "Ollama is unavailable.") from error
        if response.status_code == 404 and path in {"/api/chat", "/api/show", "/api/embed"}:
            raise ProviderError("model_not_available", "The selected model is unavailable.")
        if response.status_code == 429:
            raise ProviderError("provider_busy", "Ollama is busy.")
        if response.is_error:
            raise ProviderError("provider_error", "Ollama could not complete the request.")
        try:
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("Expected an object")
        except ValueError as error:
            raise ProviderError("invalid_response", "Ollama returned an unexpected response.") from error
        return body

    async def _list_models(self, *, chat_only: bool) -> Sequence[ModelInfo]:
        body = await self._request("/api/tags")
        entries = body.get("models")
        if not isinstance(entries, list):
            raise ProviderError("invalid_response", "Ollama returned an unexpected model list. Please try again.")
        models = {}
        for entry in entries:
            if not isinstance(entry, dict):
                raise ProviderError("invalid_response", "Ollama returned an unexpected model list. Please try again.")
            if _is_remote(entry):
                continue
            capabilities = entry.get("capabilities")
            if chat_only and isinstance(capabilities, list) and "completion" not in capabilities:
                continue
            name, size = entry.get("name"), entry.get("size")
            if not isinstance(name, str) or not name.strip() or len(name) > 256 or type(size) is not int or size < 0:
                raise ProviderError("invalid_response", "Ollama returned an unexpected model list. Please try again.")
            models[name] = ModelInfo(name, size)
        return list(models.values())

    async def list_models(self) -> Sequence[ModelInfo]:
        return await self._list_models(chat_only=True)

    async def _validate_model(self, model: str, *, operation: str | None = 'text.generate') -> list | None:
        # Validate on every request: the caller’s selection may be stale.
        # Listing/inspecting models never pulls weights or starts a cloud request.
        if _is_remote({"name": model}):
            raise ProviderError("model_not_available", "Cloud-backed models are not enabled for this provider.")
        available = {item.name for item in await self._list_models(chat_only=False)}
        if model not in available:
            raise ProviderError("model_not_available", "The selected model is unavailable.")
        details = await self._request("/api/show", {"model": model})
        if _is_remote(details):
            raise ProviderError("model_not_available", "Cloud-backed models are not enabled for this provider.")
        capabilities = details.get("capabilities")
        required = None if operation is None else {'text.generate': 'completion', 'text.embed': 'embedding'}[operation]
        if required is not None and isinstance(capabilities, list) and required not in capabilities:
            raise ProviderError("model_not_supported", "The selected model does not support the requested operation.")
        return capabilities if isinstance(capabilities, list) else None

    @staticmethod
    def _capabilities(details: dict) -> Capabilities:
        reported = details.get('capabilities')
        return Capabilities(
            operations={operation: ('supported' if capability in reported else 'unsupported')
                        if isinstance(reported, list) else 'unknown'
                        for operation, capability in (('text.generate', 'completion'), ('text.embed', 'embedding'))},
            features={'streaming': 'supported', 'tools': ('supported' if 'tools' in reported else 'unsupported')
                      if isinstance(reported, list) else 'unknown'},
            settings={name: SettingCapability('configurable') for name in
                      ('temperature', 'top_p', 'top_k', 'max_output_tokens', 'seed', 'stop', 'dimensions')})

    async def capabilities(self, model: str) -> Capabilities:
        reported = await self._validate_model(model, operation=None)
        return self._capabilities({'capabilities': reported})

    async def discover(self) -> Sequence[ProviderModel]:
        offerings = []
        for model in await self._list_models(chat_only=False):
            details = await self._request('/api/show', {'model': model.name})
            if _is_remote(details):
                continue
            metadata = details.get('details') or {}
            if not isinstance(metadata, dict):
                raise ProviderError('invalid_response', 'Ollama returned invalid model metadata.')
            # Architecture/family names are not evidence of cross-provider identity.
            offerings.append(ProviderModel(
                model.name, self._capabilities(details),
                variant=optional_text(metadata, 'quantization_level')))
        return offerings

    async def embed(self, inputs: Sequence[str], *, model: str, settings: Mapping[str, SettingValue]):
        reported = await self._validate_model(model, operation='text.embed')
        self._capabilities({'capabilities': reported}).check('text.embed', settings)
        vector_settings(settings, 'text.embed')
        body = await self._request('/api/embed', {
            'model': model, 'input': list(inputs), 'truncate': False, **settings})
        yield self._receipt(body, settings)
        entries = body.get('embeddings')
        vectors = embedding_vectors(
            [{'embedding': vector} for vector in entries] if isinstance(entries, list) else entries,
            len(inputs), indexed=False)
        for vector in vectors:
            yield vector

    @staticmethod
    def _receipt(body: dict, settings: Mapping[str, SettingValue]) -> ProviderReceipt:
        input_tokens, output_tokens = token_count(body.get('prompt_eval_count')), token_count(body.get('eval_count'))
        return ProviderReceipt(
            model=optional_text(body, 'model'), provider='ollama',
            settings=tuple(AppliedSetting(name, value, value) for name, value in settings.items()),
            usage=Usage(input_tokens, output_tokens,
                        input_tokens + output_tokens if input_tokens is not None and output_tokens is not None else None),
            finish_reason=optional_text(body, 'done_reason'))

    async def generate(self, messages: Sequence[Message], *, model: str, tools: Sequence[ToolSpec] = (),
                       settings: Mapping[str, SettingValue], stream: bool = True):
        reported = await self._validate_model(model)
        self._capabilities({'capabilities': reported}).check(
            'text.generate', settings, features=(('tools',) if tools else ()) + (('streaming',) if stream else ()))
        validate_text_settings(settings)
        payload = self._payload(messages, model, tools, reported, stream)
        if settings:
            payload['options'] = {('num_predict' if name == 'max_output_tokens' else name):
                                  list(value) if isinstance(value, tuple) else value for name, value in settings.items()}
        if not stream:
            body = await self._request('/api/chat', payload)
            yield self._receipt(body, settings)
            try:
                content, calls = self._parse(body['message'], bool(tools), 0)
            except (ValueError, KeyError, TypeError, AttributeError):
                raise ProviderError('invalid_response', 'Ollama returned an unexpected response.') from None
            if content:
                yield content
            for call in calls:
                yield call
            if body.get('done') is not True or body.get('done_reason', 'stop') != 'stop':
                raise ProviderError('response_incomplete', 'Ollama did not confirm a complete response.')
            return
        async with aclosing(self._stream_events(payload, settings)) as events:
            async for event in events:
                yield event

    @staticmethod
    def _payload(messages: Sequence[Message], model: str, tools: Sequence[ToolSpec], capabilities, stream: bool) -> dict:
        payload = {"model": model, "messages": [ollama_message(message) for message in messages], "stream": stream}
        # Offer tools only to models that report tool support; others answer in text.
        if tools and capabilities is not None and "tools" in capabilities:
            payload["tools"] = tool_definitions(tools)
        return payload

    @staticmethod
    def _parse(message, tools_offered: bool, index: int) -> tuple[str, tuple[ToolCall, ...]]:
        content = message["content"]
        if message.get("role") != "assistant" or not isinstance(content, str):
            raise ValueError("Invalid assistant response")
        calls = message.get("tool_calls") or []
        if calls and not tools_offered or not isinstance(calls, list):
            raise ValueError("Unexpected tool calls")
        return content, tuple(tool_call(item.get("id"), item["function"]["name"], item["function"].get("arguments", {}), index + i)
                              for i, item in enumerate(calls))

    async def complete_turn(self, messages: Sequence[Message], *, model: str, tools: Sequence[ToolSpec] = ()) -> Message:
        capabilities = await self._validate_model(model)
        payload = self._payload(messages, model, tools, capabilities, False)
        body = await self._request("/api/chat", payload)
        try:
            content, calls = self._parse(body["message"], "tools" in payload, 0)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ProviderError("invalid_response", "Ollama returned an unexpected response.") from error
        return Message("assistant", content, tool_calls=calls)

    async def complete(self, messages: Sequence[Message], *, model: str) -> str:
        return (await self.complete_turn(messages, model=model)).content

    async def stream(self, messages: Sequence[Message], *, model: str):
        async with aclosing(self.stream_turn(messages, model=model)) as items:
            async for item in items:
                yield item

    async def stream_turn(self, messages: Sequence[Message], *, model: str, tools: Sequence[ToolSpec] = ()):
        """Yield text deltas (str) and any requested tool calls (ToolCall)."""
        capabilities = await self._validate_model(model)
        payload = self._payload(messages, model, tools, capabilities, True)
        async with aclosing(self._stream_events(payload, {})) as events:
            async for event in events:
                if not isinstance(event, ProviderReceipt):
                    yield event

    async def _stream_events(self, payload: dict, settings: Mapping[str, SettingValue]):
        url = self.base_url.rstrip("/") + "/api/chat" if self.base_url else "/api/chat"
        try:
            async with self.client.stream("POST", url, json=payload, timeout=120) as response:
                if response.status_code == 404:
                    raise ProviderError("model_not_available", "The selected model is unavailable.")
                if response.status_code == 429:
                    raise ProviderError("provider_busy", "Ollama is busy.")
                if response.is_error:
                    raise ProviderError("provider_error", "Ollama could not complete the request.")
                count = 0
                receipt = ProviderReceipt(provider='ollama')
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        body = json.loads(line)
                        if not isinstance(body, dict) or body.get('error'):
                            raise ValueError()
                        update = self._receipt(body, settings)
                        receipt = replace(update, model=update.model or receipt.model,
                                          usage=update.usage if body.get('done') else receipt.usage)
                        yield receipt
                        content, calls = self._parse(body["message"], "tools" in payload, count)
                        if type(body.get("done")) is not bool:
                            raise ValueError()
                    except (ValueError, KeyError, TypeError, AttributeError):
                        raise ProviderError("invalid_response", "Ollama returned an unexpected streaming response.") from None
                    if content:
                        yield content
                    for call in calls:
                        count += 1
                        yield call
                    if body["done"]:
                        if body.get("done_reason", "stop") != "stop":
                            raise ProviderError("response_incomplete", "The model stopped before completing its response.")
                        return
                raise ProviderError("response_interrupted", "The connection ended before the response completed.")
        except httpx.TimeoutException:
            raise ProviderError("provider_timeout", "Ollama did not respond before the deadline.") from None
        except httpx.HTTPError:
            raise ProviderError("provider_unavailable", "The connection to Ollama was interrupted.") from None
