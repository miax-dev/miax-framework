"""Reusable agent: inference ⇄ tool execution until the model gives a final answer.

The agent orchestrates; the Neural Engine infers and the Tool Engine executes.
Assistants own identity, instructions and outward communication, and choose
whether to use this agent, configure it, or supply their own.
"""

from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
from dataclasses import dataclass

from ..messages import Message, ToolCall
from ..neural import InferenceDelta, InferenceSnapshot, NeuralEngine, TextGeneration
from ..neural.text import supports_tool_calls
from ..providers.base import ModelConnection
from ..providers.errors import ProviderError
from ..providers.inference import supports_inference
from ..tools.engine import ToolEngine, ToolResult


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolStarted:
    call: ToolCall


@dataclass(frozen=True)
class ToolFinished:
    call: ToolCall
    result: ToolResult


@dataclass(frozen=True)
class Completed:
    """The final turn's text. Earlier rounds' text was already streamed as progress."""

    text: str
    rounds: int


AgentEvent = TextDelta | ToolStarted | ToolFinished | Completed


class ToolAgent:
    def __init__(self, tools: ToolEngine | None = None, *, max_rounds: int = 8):
        self.tools, self.max_rounds = tools, max_rounds

    def run(self, neural: NeuralEngine, messages: Sequence[Message], *, connection: ModelConnection,
            model: str, stream: bool = True) -> AsyncIterator[AgentEvent]:
        """Own each round's request; closing the agent explicitly cancels it."""
        transcript = list(messages)

        async def generate():
            emitted = False
            for round_number in range(1, self.max_rounds + 1):
                specs = self.tools.specs() if self.tools is not None and supports_tool_calls(connection.provider) else ()
                if specs and supports_inference(connection.provider):
                    capabilities = await connection.provider.capabilities(model)
                    if capabilities.features.get('tools') != 'supported':
                        specs = ()
                text, calls, separated = '', [], not emitted
                request = neural.infer(TextGeneration(connection, model, transcript, tools=specs, stream=stream))
                try:
                    if stream:
                        async with aclosing(request.events()) as events:
                            async for event in events:
                                if isinstance(event, InferenceSnapshot):
                                    item = event.output.content[len(text):]
                                    text = event.output.content
                                elif isinstance(event, InferenceDelta) and isinstance(event.delta, str):
                                    item = event.delta
                                    text += item
                                else:
                                    continue
                                if not item:
                                    continue
                                if not separated and item.strip():
                                    # Keep each round's text readable as one continuous reply.
                                    separated = True
                                    yield TextDelta('\n\n')
                                emitted = emitted or bool(item.strip())
                                yield TextDelta(item)
                    reply = await request.result()
                    text, calls = reply.content, list(reply.tool_calls)
                    if not stream and text.strip():
                        if not separated:
                            yield TextDelta('\n\n')
                        emitted = True
                        yield TextDelta(text)
                finally:
                    await request.aclose()
                if not calls:
                    if not text.strip():
                        raise ProviderError('empty_response', 'The model returned an empty response.')
                    yield Completed(text, round_number)
                    return
                transcript.append(Message('assistant', text, tool_calls=tuple(calls)))
                for call in calls:
                    yield ToolStarted(call)
                    if self.tools is None:
                        raise ProviderError('unexpected_tool_call', 'The model requested a tool that was not offered.')
                    result = await self.tools.invoke(call)
                    yield ToolFinished(call, result)
                    transcript.append(Message('tool', result.content, tool_call_id=call.id, name=call.name))
            raise ProviderError('tool_rounds_exceeded', 'The assistant used too many tool steps without finishing.')
        return generate()
