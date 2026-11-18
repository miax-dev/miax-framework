"""Optional FastAPI adapter; install miax-framework[http] to use it."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from starlette.types import Lifespan

from .conversation import ConversationRunner
from .messages import Message
from .providers.errors import ProviderError
from .http_status import error_status

Content = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16000)]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: Content


class ChatRequest(BaseModel):
    connection_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
    model_config = ConfigDict(extra="forbid")
    messages: list[ChatMessage] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def validate_history(self) -> "ChatRequest":
        if self.messages[-1].role != "user":
            raise ValueError("The last message must be from the user.")
        if sum(len(message.content) for message in self.messages) > 64000:
            raise ValueError("Conversation is too long.")
        return self


class ChatResponse(BaseModel):
    message: ChatMessage
    connection_id: str
    model: str


def create_chat_app(
    assistant: ConversationRunner,
    *,
    assistant_name: str,
    lifespan: Lifespan[FastAPI] | None = None,
    reply_handler: Callable[..., Awaitable[Message]] | None = None,
) -> FastAPI:
    """Expose shared chat handling for an application-owned assistant.

    The host supplies provider resource lifetime through FastAPI's lifespan.
    Identity, instructions, model configuration, and deployment remain with it.
    """
    app = FastAPI(title=assistant_name, lifespan=lifespan)
    execute_reply = reply_handler if reply_handler is not None else assistant.reply

    @app.exception_handler(ProviderError)
    async def model_error(_request: Request, error: ProviderError):
        return JSONResponse(status_code=error_status(error), content={
            "error": {"code": error.code, "message": str(error)}
        })

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, _error: RequestValidationError):
        return JSONResponse(status_code=422, content={"error": {
            "code": "invalid_messages",
            "message": "Invalid chat request. Supply a connection, model, and non-empty messages within the conversation limits."
        }})

    @app.get("/health")
    async def health():
        return {"assistant": assistant_name}

    @app.get("/models")
    async def models():
        async def discover(connection):
            summary = {"id": connection.id, "name": connection.name, "kind": connection.kind}
            try:
                found = await connection.provider.list_models()
                return {**summary, "status": "ready" if found else "empty"}, [
                    {**asdict(model), "connection_id": connection.id, "connection_name": connection.name, "provider": connection.kind}
                    for model in found
                ]
            except ProviderError as error:
                return {**summary, "status": "error", "error": {"code": error.code, "message": str(error)}}, []

        results = await asyncio.gather(*(discover(connection) for connection in list(assistant.connections.values())))
        return {"connections": [summary for summary, _ in results], "models": [model for _, found in results for model in found]}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest):
        reply = await execute_reply(
            [Message(message.role, message.content) for message in body.messages], connection_id=body.connection_id, model=body.model
        )
        return {"message": {"role": reply.role, "content": reply.content}, "connection_id": body.connection_id, "model": body.model}

    return app
