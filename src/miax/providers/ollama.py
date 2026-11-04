"""Discover installed local models and generate using an explicit selection."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json

import httpx

from ..messages import Message
from ..models import ModelInfo
from .errors import ProviderError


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
                response = await self.client.post(url, json=payload, timeout=120 if path == "/api/chat" else 3)
        except httpx.TimeoutException as error:
            raise ProviderError("provider_timeout", "Ollama did not respond before the deadline.") from error
        except httpx.RequestError as error:
            raise ProviderError("provider_unavailable", "Ollama is unavailable.") from error
        if response.status_code == 404 and path in {"/api/chat", "/api/show"}:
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

    async def list_models(self) -> Sequence[ModelInfo]:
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
            if isinstance(capabilities, list) and "completion" not in capabilities:
                continue
            name, size = entry.get("name"), entry.get("size")
            if not isinstance(name, str) or not name.strip() or len(name) > 256 or type(size) is not int or size < 0:
                raise ProviderError("invalid_response", "Ollama returned an unexpected model list. Please try again.")
            models[name] = ModelInfo(name, size)
        return list(models.values())

    async def _validate_model(self, model: str):
        # Validate on every request: the caller’s selection may be stale.
        # Listing/inspecting models never pulls weights or starts a cloud request.
        if _is_remote({"name": model}):
            raise ProviderError("model_not_available", "Cloud-backed models are not enabled for this provider.")
        available = {item.name for item in await self.list_models()}
        if model not in available:
            raise ProviderError("model_not_available", "The selected model is unavailable.")
        details = await self._request("/api/show", {"model": model})
        if _is_remote(details):
            raise ProviderError("model_not_available", "Cloud-backed models are not enabled for this provider.")
        capabilities = details.get("capabilities")
        if isinstance(capabilities, list) and "completion" not in capabilities:
            raise ProviderError("model_not_supported", "The selected model does not support text generation.")

    async def complete(self, messages: Sequence[Message], *, model: str) -> str:
        await self._validate_model(model)
        body = await self._request("/api/chat", {
            "model": model, "messages": [asdict(message) for message in messages], "stream": False,
        })
        try:
            message = body["message"]
            content = message["content"]
            if message.get("role") != "assistant" or not isinstance(content, str):
                raise ValueError("Invalid assistant response")
        except (ValueError, KeyError, TypeError) as error:
            raise ProviderError("invalid_response", "Ollama returned an unexpected response.") from error
        return content

    async def stream(self, messages: Sequence[Message], *, model: str):
        await self._validate_model(model)
        url = self.base_url.rstrip("/") + "/api/chat" if self.base_url else "/api/chat"
        try:
            async with self.client.stream("POST", url, json={
                "model": model, "messages": [asdict(message) for message in messages], "stream": True,
            }, timeout=120) as response:
                if response.status_code == 404:
                    raise ProviderError("model_not_available", "The selected model is unavailable.")
                if response.status_code == 429:
                    raise ProviderError("provider_busy", "Ollama is busy.")
                if response.is_error:
                    raise ProviderError("provider_error", "Ollama could not complete the request.")
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        body = json.loads(line)
                        message = body["message"]
                        content = message["content"]
                        if message.get("role") != "assistant" or not isinstance(content, str) or type(body.get("done")) is not bool:
                            raise ValueError()
                    except (ValueError, KeyError, TypeError):
                        raise ProviderError("invalid_response", "Ollama returned an unexpected streaming response.") from None
                    if content:
                        yield content
                    if body["done"]:
                        if body.get("done_reason", "stop") != "stop":
                            raise ProviderError("response_incomplete", "The model stopped before completing its response.")
                        return
                raise ProviderError("response_interrupted", "The connection ended before the response completed.")
        except httpx.TimeoutException:
            raise ProviderError("provider_timeout", "Ollama did not respond before the deadline.") from None
        except httpx.HTTPError:
            raise ProviderError("provider_unavailable", "The connection to Ollama was interrupted.") from None
