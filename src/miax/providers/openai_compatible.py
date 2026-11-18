"""Text chat through an explicitly configured OpenAI-compatible HTTP endpoint."""

from collections.abc import Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
import json

import httpx

from ..messages import Message, ToolSpec
from ..models import ModelInfo
from .errors import ProviderError
from .wire import openai_message, tool_call, tool_definitions


@dataclass(frozen=True)
class OpenAICompatibleProvider:
    client: httpx.AsyncClient
    base_url: str
    models: tuple[str, ...]
    api_key: str = field(default="", repr=False)

    async def _request(self, path: str, payload: dict | None = None) -> dict:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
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

    async def list_models(self) -> Sequence[ModelInfo]:
        body = await self._request("/models")
        entries = body.get("data")
        if not isinstance(entries, list) or any(not isinstance(item, dict) or not isinstance(item.get("id"), str) for item in entries):
            raise ProviderError("invalid_response", "The provider returned an unexpected model list.")
        available = {item["id"] for item in entries}
        # Only expose models the owner enabled for chat, rather than guessing
        # capabilities from a provider's mixed embedding/image/chat catalog.
        return [ModelInfo(name) for name in self.models if name in available]

    def _payload(self, messages: Sequence[Message], model: str, tools: Sequence[ToolSpec], stream: bool) -> dict:
        if model not in self.models:
            raise ProviderError("model_not_available", "This model is not enabled for this connection.")
        payload = {"model": model, "messages": [openai_message(message) for message in messages], "stream": stream}
        if tools:
            payload["tools"] = tool_definitions(tools)
        return payload

    async def complete_turn(self, messages: Sequence[Message], *, model: str, tools: Sequence[ToolSpec] = ()) -> Message:
        body = await self._request("/chat/completions", self._payload(messages, model, tools, False))
        try:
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

    async def complete(self, messages: Sequence[Message], *, model: str) -> str:
        return (await self.complete_turn(messages, model=model)).content

    async def stream(self, messages: Sequence[Message], *, model: str):
        async with aclosing(self.stream_turn(messages, model=model)) as items:
            async for item in items:
                yield item

    async def stream_turn(self, messages: Sequence[Message], *, model: str, tools: Sequence[ToolSpec] = ()):
        """Yield text deltas (str), then any requested tool calls (ToolCall) once complete."""
        payload = self._payload(messages, model, tools, True)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            async with self.client.stream("POST", self.base_url.rstrip("/") + "/chat/completions", headers=headers,
                                          json=payload, timeout=120) as response:
                if response.status_code in {401, 403}:
                    raise ProviderError("provider_auth", "Provider authentication failed.")
                if response.status_code == 429:
                    raise ProviderError("provider_limit", "The provider's usage limit has been reached.")
                if response.status_code == 404:
                    raise ProviderError("model_not_available", "The selected model is unavailable.")
                if response.is_error:
                    raise ProviderError("provider_error", "The provider could not complete the request.")
                data, finished = [], False
                # Tool-call fragments accumulate by index until the turn finishes.
                pending: dict[int, dict] = {}
                async for line in response.aiter_lines():
                    if line.startswith("data:"):
                        data.append(line[5:].lstrip(" "))
                    elif not line and data:
                        event, data = "\n".join(data), []
                        if event == "[DONE]":
                            if not finished:
                                raise ProviderError("response_interrupted", "The provider ended before completing its response.")
                            return
                        calls = ()
                        try:
                            body = json.loads(event)
                            choices = body["choices"]
                            if not isinstance(choices, list):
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
                            if reason == "tool_calls" or (reason == "stop" and pending):
                                calls = tuple(tool_call(entry["id"], entry["name"], entry["arguments"], index)
                                              for index, entry in sorted(pending.items()))
                                pending.clear()
                        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                            raise ProviderError("invalid_response", "The provider returned an unexpected streaming response.") from None
                        if content:
                            yield content
                        for call in calls:
                            yield call
                        if reason is not None:
                            if reason not in {"stop", "tool_calls"} or (reason == "tool_calls" and not calls):
                                raise ProviderError("response_incomplete", "The provider stopped before completing its response.")
                            finished = True
                raise ProviderError("response_interrupted", "The connection ended before the response completed.")
        except httpx.TimeoutException:
            raise ProviderError("provider_timeout", "The provider did not respond before the deadline.") from None
        except httpx.HTTPError:
            raise ProviderError("provider_unavailable", "The connection to the provider was interrupted.") from None
