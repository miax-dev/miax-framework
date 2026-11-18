"""Reusable agent: inference ⇄ tool execution until the model gives a final answer.

The agent orchestrates; the Neural Engine infers and the Tool Engine executes.
Assistants own identity, instructions and outward communication, and choose
whether to use this agent, configure it, or supply their own.
"""

from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
from dataclasses import dataclass

from ..messages import Message, ToolCall
from ..neural.engine import InferenceTarget
from ..providers.errors import ProviderError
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

    def run(self, target: InferenceTarget, messages: Sequence[Message], *, stream: bool = True) -> AsyncIterator[AgentEvent]:
        """Yield progress events. Close the iterator to cancel; nothing is retained here."""
        transcript = list(messages)

        async def generate():
            emitted = False
            for round_number in range(1, self.max_rounds + 1):
                specs = self.tools.specs() if self.tools is not None and target.supports_tools else ()
                text, calls, separated = '', [], not emitted
                if stream:
                    async with aclosing(target.stream(transcript, tools=specs)) as items:
                        async for item in items:
                            if isinstance(item, ToolCall):
                                calls.append(item)
                                continue
                            if not separated and item.strip():
                                # Keep each round's text readable as one continuous reply.
                                separated = True
                                yield TextDelta('\n\n')
                            text += item
                            emitted = emitted or bool(item.strip())
                            yield TextDelta(item)
                else:
                    reply = await target.complete(transcript, tools=specs)
                    text, calls = reply.content, list(reply.tool_calls)
                    if text.strip():
                        if not separated:
                            yield TextDelta('\n\n')
                        emitted = True
                        yield TextDelta(text)
                if not calls:
                    if not text.strip():
                        raise ProviderError('empty_response', 'The model returned an empty response.')
                    yield Completed(text, round_number)
                    return
                transcript.append(Message('assistant', text, tool_calls=tuple(calls)))
                for call in calls:
                    yield ToolStarted(call)
                    result = await self.tools.invoke(call)
                    yield ToolFinished(call, result)
                    transcript.append(Message('tool', result.content, tool_call_id=call.id, name=call.name))
            raise ProviderError('tool_rounds_exceeded', 'The assistant used too many tool steps without finishing.')
        return generate()
