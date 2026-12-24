"""The tool loop: let a model answer, running the tools it asks for, until it replies.

The caller supplies the model and the messages; the loop owns offering tools,
running calls through the Tool Engine and feeding results back. It keeps no
conversation of its own.
"""

from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import logging
import re
from typing import TYPE_CHECKING, Any, Literal, Protocol

from miax.neural.request import InferenceDelta, ObserverLagged, RequestHandle
from miax.neural.text.messages import Message, ToolSpec
from miax.observe import span

if TYPE_CHECKING:
    from .engine import RegisteredTool, ToolEngine, ToolInvocationContext, ToolResult

log = logging.getLogger(__name__)

_EXPOSED = re.compile(r'^[A-Za-z0-9_-]{1,64}$')

type LoopEventKind = Literal['delta', 'message', 'tool_call', 'tool_result', 'limit', 'finished']


class Model(Protocol):
    """Anything that can generate an assistant message, such as ``miax.neural.NeuralModel``."""

    def generate(self, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()) -> RequestHandle: ...


@dataclass(frozen=True)
class ToolOffer:
    """Which registered tools a model may use.

    ``providers`` limits the offer to those providers (``None`` offers all),
    ``exclude`` removes tool names, and ``allow`` decides per tool.
    """

    providers: frozenset[str] | None = None
    exclude: frozenset[str] = frozenset()
    allow: Callable[['RegisteredTool'], bool] | None = None

    def includes(self, tool: 'RegisteredTool') -> bool:
        return ((self.providers is None or tool.provider_id in self.providers)
                and tool.name not in self.exclude
                and (self.allow is None or bool(self.allow(tool))))


NOTHING = ToolOffer(providers=frozenset())


@dataclass(frozen=True)
class OfferedTools:
    """Tools as a model sees them. A name offered by two providers is prefixed with its provider."""

    specs: tuple[ToolSpec, ...]
    guidance: str
    routes: Mapping[str, tuple[str, str]]

    def route(self, exposed: str) -> tuple[str, str] | None:
        """The registered tool name and provider behind a name the model used."""
        return self.routes.get(exposed)


@dataclass(frozen=True)
class LoopEvent:
    """One step of the loop.

    ``delta`` streams text; ``message`` is each assistant message; ``tool_call`` and
    ``tool_result`` frame each call; ``limit`` reports the step limit; ``finished``
    carries the reply ``text``, the ``steps`` taken, whether the loop ``stopped`` at
    the limit, and the ``messages`` the loop added (assistant and tool turns).
    """

    kind: LoopEventKind
    data: Mapping[str, Any] = field(default_factory=dict)


def offer_tools(engine: 'ToolEngine', offer: ToolOffer) -> OfferedTools:
    tools = [tool for tool in engine.specs() if offer.includes(tool)]
    counts: dict[str, int] = {}
    for tool in tools:
        counts[tool.name] = counts.get(tool.name, 0) + 1
    specs, routes = [], {}
    for tool in tools:
        exposed = tool.name if counts[tool.name] == 1 else f'{tool.provider_id}__{tool.name}'
        if not _EXPOSED.fullmatch(exposed):
            digest = hashlib.sha256(f'{tool.provider_id}:{tool.name}'.encode()).hexdigest()[:12]
            exposed = f'{tool.name[:50]}__{digest}'
        if exposed in routes:
            continue
        routes[exposed] = (tool.name, tool.provider_id)
        specs.append(ToolSpec(exposed, tool.description, tool.parameters))
    providers = [provider for _, provider in routes.values()]
    return OfferedTools(tuple(specs), engine.guidance(providers), routes)


def with_guidance(messages: Sequence[Message], guidance: str) -> list[Message]:
    """Add tool guidance to the system message, or start with one."""
    messages = list(messages)
    if not guidance:
        return messages
    if messages and messages[0].role == 'system':
        messages[0] = Message('system', f'{messages[0].content.rstrip()}\n\n{guidance}')
    else:
        messages.insert(0, Message('system', guidance))
    return messages


def tidy(messages: Sequence[Message]) -> list[Message]:
    """Keep tool calls paired with their results and merge adjacent user turns."""
    result: list[Message] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.role == 'tool':
            index += 1
            continue
        if message.role == 'assistant' and message.tool_calls:
            answers = []
            cursor = index + 1
            while cursor < len(messages) and messages[cursor].role == 'tool':
                answers.append(messages[cursor])
                cursor += 1
            answered = {answer.tool_call_id for answer in answers}
            calls = tuple(call for call in message.tool_calls if call.id in answered)
            if calls or message.content:
                result.append(Message('assistant', message.content, tool_calls=calls))
                ids = {call.id for call in calls}
                result.extend(answer for answer in answers if answer.tool_call_id in ids)
            index = cursor
            continue
        if message.role == 'user' and result and result[-1].role == 'user':
            result[-1] = Message('user', result[-1].content + '\n\n' + message.content)
        else:
            result.append(message)
        index += 1
    return result


async def converse(engine: 'ToolEngine', model: Model, messages: Sequence[Message], *,
                   offer: ToolOffer = ToolOffer(), context: 'ToolInvocationContext | None' = None,
                   max_steps: int = 24,
                   on_limit: Callable[[int], Awaitable[bool]] | None = None) -> AsyncIterator[LoopEvent]:
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError('max_steps must be a positive integer.')
    offered = offer_tools(engine, offer)
    transcript = tidy(with_guidance(messages, offered.guidance))
    added: list[Message] = []
    steps, allowed = 0, max_steps
    ids = {} if context is None else {'task_id': context.task_id, 'conversation_id': context.conversation_id,
                                      'request_id': context.request_id}
    with span('tool.loop', logger=log, tools=len(offered.specs), **ids) as step:
        while True:
            if steps >= allowed:
                yield LoopEvent('limit', {'steps': steps})
                if on_limit is None or not await on_limit(steps):
                    step.set(steps=steps, stopped=True)
                    yield LoopEvent('finished', {'text': '', 'steps': steps, 'stopped': True,
                                                 'messages': tuple(added)})
                    return
                allowed += max_steps
            handle = model.generate(transcript, offered.specs)
            try:
                async for event in handle.events():
                    if isinstance(event, InferenceDelta) and isinstance(event.delta, str) and event.delta:
                        yield LoopEvent('delta', {'text': event.delta})
            except ObserverLagged:
                pass
            except BaseException:
                handle.cancel()
                raise
            message: Message = await handle.result()
            steps += 1
            reply = Message('assistant', message.content, tool_calls=tuple(message.tool_calls))
            transcript.append(reply)
            added.append(reply)
            yield LoopEvent('message', {'text': message.content, 'final': not message.tool_calls})
            if not message.tool_calls:
                step.set(steps=steps, stopped=False)
                yield LoopEvent('finished', {'text': message.content, 'steps': steps, 'stopped': False,
                                             'messages': tuple(added)})
                return
            for call in message.tool_calls:
                yield LoopEvent('tool_call', {'id': call.id, 'name': call.name, 'arguments': dict(call.arguments)})
                result = await _call(engine, offered, call.name, call.arguments, context)
                answer = Message('tool', result.content, tool_call_id=call.id, name=call.name)
                transcript.append(answer)
                added.append(answer)
                yield LoopEvent('tool_result', {'id': call.id, 'name': call.name, 'code': result.code,
                                                'is_error': result.is_error, 'content': result.content})


async def _call(engine: 'ToolEngine', offered: OfferedTools, name: str, arguments: Mapping[str, Any],
                context: 'ToolInvocationContext | None') -> 'ToolResult':
    from .engine import ToolResult
    route = offered.route(name)
    if route is None:
        return ToolResult(f'Tool {name} is not available here.', code='unknown_tool')
    tool, provider = route
    return await engine.invoke(tool, arguments, provider=provider, context=context)
