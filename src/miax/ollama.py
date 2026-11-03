from collections.abc import Sequence
from dataclasses import asdict, dataclass

import httpx

from .conversation import Message, ModelError


@dataclass(frozen=True)
class OllamaModel:
    client: httpx.AsyncClient
    model: str

    async def complete(self, messages: Sequence[Message]) -> str:
        if not self.model:
            raise ModelError(
                "model_not_configured",
                "No local model is configured. Configure a downloaded Ollama model and try again.",
                503,
            )
        try:
            response = await self.client.post(
                "/api/chat",
                json={
                    "model": self.model,
                    "messages": [asdict(message) for message in messages],
                    "stream": False,
                },
            )
        except httpx.TimeoutException as error:
            raise ModelError("model_timeout", "The local model took too long to respond. Please try again.", 504) from error
        except httpx.RequestError as error:
            raise ModelError("model_unavailable", "Cannot reach Ollama. Start your local Ollama server and try again.", 503) from error

        if response.status_code == 404:
            raise ModelError("model_not_found", "Ollama could not find the configured model. Check OLLAMA_MODEL against ollama list.", 503)
        if response.status_code == 429:
            raise ModelError("model_busy", "The local model is busy. Please try again shortly.", 503)
        if response.is_error:
            raise ModelError("model_failed", "Ollama could not complete this request. Check its local logs and try again.")
        try:
            body = response.json()
            message = body["message"]
            content = message["content"]
            if message.get("role") != "assistant" or not isinstance(content, str):
                raise ValueError("Invalid assistant response")
        except (ValueError, KeyError, TypeError) as error:
            raise ModelError("invalid_response", "Ollama returned an unexpected response. Please try again.") from error
        return content
