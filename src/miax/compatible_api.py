"""Text chat through an explicitly configured OpenAI-compatible HTTP endpoint."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import json

import httpx

from .conversation import Message, ModelError, ModelInfo


@dataclass(frozen=True)
class CompatibleAPIProvider:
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
            raise ModelError("provider_timeout", "The provider took too long to respond. Try again.", 504) from error
        except httpx.RequestError as error:
            raise ModelError("provider_unavailable", "Cannot reach this connection. Review it in Settings.", 503) from error
        if response.status_code in {401, 403}:
            raise ModelError("provider_auth", "This connection needs a valid API key. Review it in Settings.", 401)
        if response.status_code == 429:
            raise ModelError("provider_limit", "This provider's usage limit has been reached. Try later or choose another model.", 429)
        if response.status_code == 404 and payload is not None:
            raise ModelError("model_not_available", "This model is unavailable. Choose another model or review Settings.", 409)
        if response.is_error:
            raise ModelError("provider_error", "The provider could not complete this request. Try again.")
        try:
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError()
        except ValueError as error:
            raise ModelError("invalid_response", "The provider returned an unexpected response.") from error
        return body

    async def list_models(self) -> Sequence[ModelInfo]:
        body = await self._request("/models")
        entries = body.get("data")
        if not isinstance(entries, list) or any(not isinstance(item, dict) or not isinstance(item.get("id"), str) for item in entries):
            raise ModelError("invalid_response", "The provider returned an unexpected model list.")
        available = {item["id"] for item in entries}
        # Only expose models the owner enabled for chat, rather than guessing
        # capabilities from a provider's mixed embedding/image/chat catalog.
        return [ModelInfo(name) for name in self.models if name in available]

    async def complete(self, messages: Sequence[Message], *, model: str) -> str:
        if model not in self.models:
            raise ModelError("model_not_available", "This model is not enabled for this connection.", 409)
        body = await self._request("/chat/completions", {
            "model": model, "messages": [asdict(message) for message in messages], "stream": False,
        })
        try:
            message = body["choices"][0]["message"]
            if not isinstance(message, dict) or message.get("role") != "assistant" or not isinstance(message["content"], str):
                raise ValueError()
            return message["content"]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ModelError("invalid_response", "The provider returned an unexpected chat response.") from error

    async def stream(self, messages: Sequence[Message], *, model: str):
        if model not in self.models:
            raise ModelError("model_not_available", "This model is not enabled for this connection.", 409)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            async with self.client.stream("POST", self.base_url.rstrip("/") + "/chat/completions", headers=headers, json={
                "model": model, "messages": [asdict(message) for message in messages], "stream": True,
            }, timeout=120) as response:
                if response.status_code in {401, 403}:
                    raise ModelError("provider_auth", "This connection needs a valid API key. Review it in Settings.", 401)
                if response.status_code == 429:
                    raise ModelError("provider_limit", "This provider's usage limit has been reached. Try later or choose another model.", 429)
                if response.status_code == 404:
                    raise ModelError("model_not_available", "This model is unavailable. Choose another model or review Settings.", 409)
                if response.is_error:
                    raise ModelError("provider_error", "The provider could not complete this request. Try again.")
                data, finished = [], False
                async for line in response.aiter_lines():
                    if line.startswith("data:"):
                        data.append(line[5:].lstrip(" "))
                    elif not line and data:
                        event, data = "\n".join(data), []
                        if event == "[DONE]":
                            if not finished:
                                raise ModelError("response_interrupted", "The provider ended before completing its response.")
                            return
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
                            if choice.get("index", 0) != 0 or delta.get("tool_calls") or (content is not None and not isinstance(content, str)):
                                raise ValueError()
                            if finished and content:
                                raise ValueError()
                            reason = choice.get("finish_reason")
                        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                            raise ModelError("invalid_response", "The provider returned an unexpected streaming response.") from None
                        if content:
                            yield content
                        if reason is not None:
                            if reason != "stop":
                                raise ModelError("response_incomplete", "The provider stopped before completing its response. Try a shorter request.")
                            finished = True
                raise ModelError("response_interrupted", "The connection ended before the response completed.")
        except httpx.TimeoutException:
            raise ModelError("provider_timeout", "The provider took too long to respond. Try again.", 504) from None
        except httpx.HTTPError:
            raise ModelError("provider_unavailable", "The connection to this provider was interrupted. Review it in Settings.", 503) from None
