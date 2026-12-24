"""Text chat through an explicitly configured OpenAI-compatible HTTP endpoint."""

from collections.abc import Callable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
import json
from types import MappingProxyType
from urllib.parse import urlparse

import httpx

from miax.neural.text.messages import Message, ToolSpec
from miax.neural.errors import ProviderError
from miax.neural.providers._http import check_status, sse_data
from miax.neural.providers.capabilities import (
    AppliedSetting, Capabilities, ProviderModel, ProviderReceipt, SettingValue,
    optional_text, usage_from_openai, validate_text_settings,
)
from miax.neural.providers._wire import openai_message, tool_call, tool_definitions
from miax.neural.vectors.contracts import embedding_vectors, ranking_results, vector_settings


def catalog_properties(entry: dict) -> dict[str, str | int]:
    """Facts carried on a catalog record: price, context length and reasoning."""
    properties: dict[str, str | int] = {}
    pricing = entry.get("pricing")
    if isinstance(pricing, dict):
        for source, name in (("prompt", "price_prompt"), ("completion", "price_completion")):
            value = pricing.get(source)
            if isinstance(value, str) and value.strip():
                properties[name] = value.strip()
    context = entry.get("context_length")
    if type(context) is int and context >= 0:
        properties["context_length"] = context
    reasoning = entry.get("reasoning")
    if isinstance(reasoning, dict):
        if reasoning.get("mandatory") is True:
            properties["reasoning"] = "mandatory"
        elif reasoning.get("default_enabled") is True:
            properties["reasoning"] = "default"
        else:
            properties["reasoning"] = "optional"
    return properties


@dataclass(frozen=True)
class OpenAICompatibleProvider:
    client: httpx.AsyncClient
    base_url: str
    models: tuple[str, ...]
    api_key: str = field(default="", repr=False)
    model_capabilities: Mapping[str, Capabilities] = field(default_factory=dict)
    stream_usage: bool = False
    # Receives each chat response's headers and status, for example to track rate-limit reports.
    response_observer: Callable[[Mapping[str, str], int], None] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, 'models', tuple(self.models))
        object.__setattr__(self, 'model_capabilities', MappingProxyType(dict(self.model_capabilities)))

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _observe(self, response: httpx.Response) -> None:
        if self.response_observer is None:
            return
        try:
            self.response_observer(dict(response.headers), response.status_code)
        except Exception:  # noqa: BLE001 - observation never changes the response
            pass

    async def _request(self, path: str, payload: dict | None = None) -> dict:
        headers = self._headers
        url = self.base_url.rstrip("/") + path
        try:
            if payload is None:
                response = await self.client.get(url, headers=headers, timeout=5)
            else:
                response = await self.client.post(url, headers=headers, json=payload, timeout=120)
        except httpx.TimeoutException as error:
            raise ProviderError("provider_timeout", "The provider did not respond before the deadline.") from error
        except httpx.RequestError as error:
            raise ProviderError("provider_unavailable", "The provider is unreachable.") from error
        if payload is not None and path == '/chat/completions':
            self._observe(response)
        if response.status_code in {401, 403}:
            raise ProviderError("provider_auth", "Provider authentication failed.")
        if response.status_code == 429:
            raise ProviderError("provider_limit", "The provider's usage limit has been reached.")
        if response.status_code == 404 and payload is not None:
            raise ProviderError("model_not_available", "The selected model is unavailable.")
        if response.is_error:
            raise ProviderError("provider_error", "The provider could not complete the request.")
        try:
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError()
        except ValueError as error:
            raise ProviderError("invalid_response", "The provider returned an unexpected response.") from error
        return body

    async def discover(self) -> Sequence[ProviderModel]:
        def capabilities_for(entry: dict) -> Capabilities:
            architecture = entry.get("architecture")
            outputs = architecture.get("output_modalities") if isinstance(architecture, dict) else None
            parameters = entry.get("supported_parameters")
            if isinstance(outputs, list) and "text" not in outputs:
                text = "unsupported"
            else:
                text = "supported"
            if isinstance(parameters, list) and all(isinstance(item, str) for item in parameters):
                tools = "supported" if "tools" in parameters else "unsupported"
            else:
                tools = "supported"
            return Capabilities(operations={"text.generate": text}, features={"streaming": "supported", "tools": tools})

        body = await self._request("/models")
        entries = body.get("data")
        if not isinstance(entries, list) or any(
                not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip()
                for item in entries):
            raise ProviderError("invalid_response", "The provider returned an unexpected model list.")
        catalog: dict[str, dict] = {}
        for entry in entries:
            catalog.setdefault(entry["id"], entry)
        # No selection publishes the catalog. A selection still limits it.
        names = [name for name in self.models if name in catalog] if self.models else list(catalog)
        return [ProviderModel(name, self.model_capabilities.get(name, capabilities_for(catalog[name])),
                              properties=catalog_properties(catalog[name]))
                for name in names]

    async def capabilities(self, model: str) -> Capabilities:
        if self.models and model not in self.models:
            raise ProviderError('model_not_available', 'This model is not enabled for this connection.')
        for offering in await self.discover():
            if offering.id == model:
                return offering.capabilities
        raise ProviderError('model_not_available', 'The selected model is no longer available.')

    def _payload(self, messages: Sequence[Message], model: str, tools: Sequence[ToolSpec], stream: bool,
                 settings: Mapping[str, SettingValue] | None = None) -> dict:
        if self.models and model not in self.models:
            raise ProviderError("model_not_available", "This model is not enabled for this connection.")
        payload = {"model": model, "messages": [openai_message(message) for message in messages], "stream": stream}
        if tools:
            payload["tools"] = tool_definitions(tools)
        validate_text_settings(settings or {})
        for name, value in (settings or {}).items():
            if name == 'top_k':
                raise ProviderError('setting_unsupported', 'This endpoint adapter does not encode top_k.')
            payload['max_tokens' if name == 'max_output_tokens' else name] = list(value) if isinstance(value, tuple) else value
        if stream and self.stream_usage:
            payload['stream_options'] = {'include_usage': True}
        return payload

    @staticmethod
    def _parse_complete(body: dict, tools: Sequence[ToolSpec]) -> Message:
        try:
            if not isinstance(body.get('choices'), list) or len(body['choices']) != 1:
                raise ValueError()
            message = body["choices"][0]["message"]
            if not isinstance(message, dict) or message.get("role") != "assistant":
                raise ValueError()
            calls = message.get("tool_calls") or []
            content = message["content"]
            if content is None and calls:
                content = ""
            if not isinstance(content, str) or not isinstance(calls, list) or (calls and not tools):
                raise ValueError()
            return Message("assistant", content, tool_calls=tuple(
                tool_call(item.get("id"), item["function"]["name"], item["function"].get("arguments"), index)
                for index, item in enumerate(calls)))
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
            raise ProviderError("invalid_response", "The provider returned an unexpected chat response.") from error

    def _receipt(self, body: dict, previous: ProviderReceipt) -> ProviderReceipt:
        return replace(previous, model=optional_text(body, 'model') or previous.model,
                       request_id=optional_text(body, 'id') or previous.request_id,
                       usage=usage_from_openai(body) if body.get('usage') is not None else previous.usage)

    def _vector_payload(self, model: str, settings: Mapping[str, SettingValue], operation: str) -> dict:
        if self.models and model not in self.models:
            raise ProviderError('model_not_available', 'This model is not enabled for this connection.')
        vector_settings(settings, operation)
        return {'model': model, **settings}

    async def embed(self, inputs: Sequence[str], *, model: str, settings: Mapping[str, SettingValue]):
        payload = self._vector_payload(model, settings, 'text.embed')
        body = await self._request('/embeddings', {**payload, 'input': list(inputs), 'encoding_format': 'float'})
        yield self._receipt(body, ProviderReceipt(settings=tuple(
            AppliedSetting(name, value, value) for name, value in settings.items())))
        for vector in embedding_vectors(body.get('data'), len(inputs)):
            yield vector

    async def rerank(self, query: str, documents: Sequence[str], *, model: str,
                     settings: Mapping[str, SettingValue]):
        payload = self._vector_payload(model, settings, 'text.rerank')
        body = await self._request('/rerank', {**payload, 'query': query, 'documents': list(documents)})
        yield self._receipt(body, ProviderReceipt(settings=tuple(
            AppliedSetting(name, value, value) for name, value in settings.items())))
        limit = settings.get('top_n', len(documents))
        if not isinstance(limit, int):
            raise ProviderError('invalid_setting', 'top_n must be an integer.')
        for result in ranking_results(body.get('results'), len(documents), limit):
            yield result

    @property
    def web_search_available(self) -> bool:
        return urlparse(self.base_url).hostname == 'api.openai.com'

    async def web_search(self, query: str, *, model: str, limit: int = 8) -> dict:
        """OpenAI's hosted web search through the Responses API; other endpoints refuse."""
        if not self.web_search_available:
            raise ProviderError('web_search_unsupported', 'This endpoint has no known native web search.')
        body = await self._request('/responses', {
            'model': model, 'input': query, 'tools': [{'type': 'web_search'}],
            'include': ['web_search_call.action.sources']})
        answer: list[str] = []
        sources: dict[str, dict] = {}
        for item in body.get('output') or ():
            if not isinstance(item, dict):
                continue
            if item.get('type') == 'message':
                for part in item.get('content') or ():
                    if isinstance(part, dict) and part.get('type') == 'output_text':
                        answer.append(part.get('text') or '')
                        for note in part.get('annotations') or ():
                            if isinstance(note, dict) and note.get('type') == 'url_citation' and note.get('url'):
                                sources.setdefault(note['url'], {'url': note['url'], 'title': note.get('title', '')})
            elif item.get('type') == 'web_search_call':
                for source in (item.get('action') or {}).get('sources') or ():
                    if isinstance(source, dict) and source.get('url'):
                        sources.setdefault(source['url'], {'url': source['url'], 'title': source.get('title', '')})
        return {'answer': '\n'.join(answer).strip() or None, 'sources': list(sources.values())[:limit]}

    async def generate(self, messages: Sequence[Message], *, model: str, tools: Sequence[ToolSpec] = (),
                       settings: Mapping[str, SettingValue], stream: bool = True):
        payload = self._payload(messages, model, tools, stream, settings)
        sent = tuple(AppliedSetting(name, value, value) for name, value in settings.items())
        if stream:
            async with aclosing(self._stream_events(payload, tools, sent)) as events:
                async for event in events:
                    yield event
            return
        body = await self._request('/chat/completions', payload)
        receipt = self._receipt(body, ProviderReceipt(settings=sent))
        yield receipt
        reply = self._parse_complete(body, tools)
        reason = body['choices'][0].get('finish_reason')
        if reason is not None and not isinstance(reason, str):
            raise ProviderError('invalid_response', 'The provider returned an invalid completion reason.')
        yield replace(receipt, finish_reason=reason)
        if reply.content:
            yield reply.content
        for call in reply.tool_calls:
            yield call
        if reason not in {'stop', 'tool_calls'} or (reason == 'tool_calls' and not reply.tool_calls):
            raise ProviderError('response_incomplete', 'The provider did not confirm a complete response.')

    async def _stream_events(self, payload: dict, tools: Sequence[ToolSpec], settings: tuple[AppliedSetting, ...]):
        receipt = ProviderReceipt(settings=settings)
        try:
            async with self.client.stream("POST", self.base_url.rstrip("/") + "/chat/completions", headers=self._headers,
                                          json=payload, timeout=120) as response:
                self._observe(response)
                check_status(response)
                finished = False
                # Tool-call fragments accumulate by index until the turn finishes.
                pending: dict[int, dict] = {}
                async for event in sse_data(response):
                    if event:
                        if event == "[DONE]":
                            if not finished:
                                raise ProviderError("response_interrupted", "The provider ended before completing its response.")
                            return
                        calls = ()
                        try:
                            body = json.loads(event)
                            if not isinstance(body, dict) or body.get('error'):
                                raise ValueError()
                            receipt = self._receipt(body, receipt)
                            yield receipt
                            choices = body["choices"]
                            if not isinstance(choices, list) or len(choices) > 1:
                                raise ValueError()
                            if not choices:  # Optional usage-only event.
                                continue
                            choice = choices[0]
                            delta = choice["delta"]
                            content = delta.get("content")
                            fragments = delta.get("tool_calls")
                            if choice.get("index", 0) != 0 or (fragments and not tools) or (content is not None and not isinstance(content, str)):
                                raise ValueError()
                            if finished and (content or fragments):
                                raise ValueError()
                            for fragment in fragments or ():
                                entry = pending.setdefault(int(fragment.get("index", 0)), {"id": None, "name": "", "arguments": ""})
                                function = fragment.get("function") or {}
                                entry["id"] = fragment.get("id") or entry["id"]
                                entry["name"] += function.get("name") or ""
                                entry["arguments"] += function.get("arguments") or ""
                            reason = choice.get("finish_reason")
                            if reason is not None and not isinstance(reason, str):
                                raise ValueError()
                            if reason == "tool_calls" or (reason == "stop" and pending):
                                calls = tuple(tool_call(entry["id"], entry["name"], entry["arguments"], index)
                                              for index, entry in sorted(pending.items()))
                                pending.clear()
                        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                            raise ProviderError("invalid_response", "The provider returned an unexpected streaming response.") from None
                        # A completed tool call is often followed by a usage event that repeats the finish reason.
                        if finished and not content and not fragments:
                            continue
                        if content:
                            yield content
                        for call in calls:
                            yield call
                        if reason is not None:
                            receipt = replace(receipt, finish_reason=reason)
                            yield receipt
                            if reason not in {"stop", "tool_calls"} or (reason == "tool_calls" and not calls):
                                raise ProviderError("response_incomplete", "The provider stopped before completing its response.")
                            finished = True
                raise ProviderError("response_interrupted", "The connection ended before the response completed.")
        except httpx.TimeoutException:
            raise ProviderError("provider_timeout", "The provider did not respond before the deadline.") from None
        except httpx.HTTPError:
            raise ProviderError("provider_unavailable", "The connection to the provider was interrupted.") from None
