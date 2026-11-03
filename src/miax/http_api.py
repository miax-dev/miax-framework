"""Optional FastAPI adapter; install miax-framework[http] to use it."""

from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from starlette.types import Lifespan

from .conversation import Assistant, Message, ModelError

Content = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16000)]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: Content


class ChatRequest(BaseModel):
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
    model: str


def create_chat_app(
    assistant: Assistant,
    *,
    assistant_name: str,
    provider_name: str,
    lifespan: Lifespan[FastAPI] | None = None,
) -> FastAPI:
    """Expose shared chat handling for an application-owned assistant.

    The host supplies provider resource lifetime through FastAPI's lifespan.
    Identity, instructions, model configuration, and deployment remain with it.
    """
    app = FastAPI(title=assistant_name, lifespan=lifespan)

    @app.exception_handler(ModelError)
    async def model_error(_request: Request, error: ModelError):
        return JSONResponse(status_code=error.status, content={
            "error": {"code": error.code, "message": str(error)}
        })

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, _error: RequestValidationError):
        return JSONResponse(status_code=422, content={"error": {
            "code": "invalid_messages",
            "message": "Choose a model and send a non-empty message (up to 16,000 characters). If the conversation is full, start a new chat."
        }})

    @app.get("/health")
    async def health():
        return {"assistant": assistant_name, "provider": provider_name}

    @app.get("/models")
    async def models():
        return {"provider": provider_name, "models": [asdict(model) for model in await assistant.provider.list_models()]}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest):
        reply = await assistant.reply(
            [Message(message.role, message.content) for message in body.messages], model=body.model
        )
        return {"message": asdict(reply), "model": body.model}

    return app
