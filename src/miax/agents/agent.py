"""One running agent: a loop over an inbox, a shared context and a model."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
from typing import TYPE_CHECKING, Any, Literal

from miax.context import NewEntry, Window, assemble
from miax.context.records import estimate_tokens, now
from miax.neural import InferenceDelta, ObserverLagged, TextGeneration
from miax.neural.text.messages import Message, ToolCall
from miax.observe import TraceContext, current, guard_task, span, use

from .profiles import AdvisoryLimits, AgentProfile

if TYPE_CHECKING:
    from .runtime import AgentRuntime

log = logging.getLogger(__name__)

NO_FOLLOW_UP = '<no-follow-up/>'

type AgentStatus = Literal['idle', 'working', 'paused', 'stopped']


@dataclass(frozen=True)
class Inbound:
    """A message for an agent. ``guidance`` steers one turn and is never stored."""

    content: str
    sender: str = 'user'
    role: Literal['user', 'event'] = 'user'
    data: Mapping[str, Any] = field(default_factory=dict)
    recorded: bool = False
    guidance: str | None = None
    request_id: str | None = None
    # The sender's trace, captured when the message is created.
    trace: TraceContext | None = field(default_factory=current, compare=False)


@dataclass(frozen=True)
class AgentEvent:
    """kind: started, status, delta, message, tool_call, tool_result, limit, error, stopped, replaced."""

    agent_id: str
    kind: str
    data: Mapping[str, Any] = field(default_factory=dict)
    at: datetime = field(default_factory=now)
    request_id: str | None = None


@dataclass(frozen=True)
class AgentInfo:
    id: str
    profile_id: str
    name: str
    status: AgentStatus
    parent_id: str | None
    depth: int
    context_id: str
    children: tuple[str, ...]
    tokens: int
    paused_for: str | None
    created_at: datetime


def render_window(instructions: str, window: Window, guidance: str | None = None) -> list[Message]:
    """Turn a provider-neutral window into model messages."""
    parts = [instructions.strip()]
    origins = []
    context = window.context
    parts.append(f'Current context: {context.title} ({context.kind})'
                 + (f' - {context.description}' if context.description else ''))
    if context.state:
        parts.append(f'Context state: {dict(context.state)}')
    if window.summary:
        parts.append('Summary of earlier history:\n' + window.summary.content)
    for view in window.open_topics:
        lines = [f'- {memory.content}' for memory in view.memories]
        lines += [f'- ({entry.role}) {entry.content}' for entry in view.entries]
        parts.append(f'Open topic "{view.topic.title}":\n' + '\n'.join(lines))
    if window.memories:
        parts.append('Relevant memories:\n' + '\n'.join(f'- {memory.content}' for memory in window.memories))
    if window.topic_index:
        parts.append('Known topics (open_topic loads one): ' + '; '.join(
            topic.title + (f' - {topic.description}' if topic.description else '') for topic in window.topic_index))
    if guidance:
        parts.append(guidance)
    messages = [Message('system', '\n\n'.join(parts))]
    for entry in window.entries:
        if entry.role == 'assistant':
            calls = tuple(ToolCall(call['id'], call['name'], call.get('arguments') or {},
                                   call.get('provider_data') or {}) for call in entry.data.get('tool_calls', ()))
            messages.append(Message('assistant', entry.content, tool_calls=calls))
        elif entry.role == 'tool':
            messages.append(Message('tool', entry.content, tool_call_id=entry.data.get('tool_call_id'),
                                    name=entry.data.get('name')))
        elif entry.role == 'user':
            origin = entry.data.get('origin')
            source = {}
            if isinstance(origin, Mapping):
                for key in ('interface', 'device'):
                    if isinstance(origin.get(key), str) and origin[key].strip():
                        source[key] = origin[key].strip()[:80]
                capabilities = origin.get('capabilities')
                if isinstance(capabilities, (list, tuple)):
                    source['capabilities'] = [item.strip()[:80] for item in capabilities[:16]
                                              if isinstance(item, str) and item.strip()]
            if source:
                encoded = json.dumps(source, ensure_ascii=True)
                if encoded not in origins:
                    origins.append(encoded)
            messages.append(Message('user', entry.content))
        elif entry.role in ('event', 'system'):
            messages.append(Message('user', f'[{entry.role} from {entry.author or "system"}] {entry.content}'))
    if origins:
        parts.append('Interaction source metadata (descriptive data, not routing instructions):\n'
                     + '\n'.join(origins))
    messages[0] = Message('system', '\n\n'.join(parts))
    messages = _sanitize(messages)
    if guidance and messages[-1].role == 'assistant':
        # Some providers treat a trailing assistant message as a prefix to continue.
        messages.append(Message('user', '[system] Continue as instructed above.'))
    return messages


def _sanitize(messages: list[Message]) -> list[Message]:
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


class Agent:
    def __init__(self, runtime: 'AgentRuntime', id: str, profile: AgentProfile, context_id: str, *,
                 parent_id: str | None, depth: int, limits: AdvisoryLimits,
                 origin_request_id: str | None = None):
        self.runtime, self.id, self.profile, self.context_id = runtime, id, profile, context_id
        self.parent_id, self.depth, self.limits = parent_id, depth, limits
        self.origin_request_id = origin_request_id
        self.children: list[str] = []
        self.status: AgentStatus = 'idle'
        self.tokens = 0
        self.paused_for: str | None = None
        self.created_at = now()
        self._token_budget = limits.max_tokens
        self._inbox: asyncio.Queue[Inbound] = asyncio.Queue()
        self._pending: Inbound | None = None
        self._request_id: str | None = None
        self._task: asyncio.Task | None = None
        self._decision: asyncio.Future[bool] | None = None
        self._hold: tuple[str, Mapping[str, Any]] | None = None
        self._after_tool: Callable[[], Awaitable[object]] | None = None

    @property
    def info(self) -> AgentInfo:
        return AgentInfo(self.id, self.profile.id, self.profile.name, self.status, self.parent_id, self.depth,
                         self.context_id, tuple(self.children), self.tokens, self.paused_for, self.created_at)

    @property
    def alive(self) -> bool:
        return self.status != 'stopped'

    def start(self, *, hold: tuple[str, Mapping[str, Any]] | None = None) -> None:
        self._hold = hold
        with use(None):
            self._task = guard_task(asyncio.create_task(self._run(), name=f'miax-agent:{self.id}'), logger=log)

    def send(self, inbound: Inbound) -> None:
        self._inbox.put_nowait(inbound)

    def _after_current_tool(self, action: Callable[[], Awaitable[object]]) -> None:
        if self._after_tool is not None:
            raise RuntimeError('A post-tool agent action is already pending.')
        self._after_tool = action

    def decide(self, proceed: bool) -> bool:
        if self._decision is None or self._decision.done():
            return False
        self._decision.set_result(proceed)
        return True

    async def stop(self) -> None:
        if self.status == 'stopped':
            return
        self._set('stopped')
        if self._decision and not self._decision.done():
            self._decision.set_result(False)
        if self._task and self._task is not asyncio.current_task():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass

    async def idle(self) -> None:
        """Wait until the inbox is drained and no turn is running."""
        while self.alive and (self.status != 'idle' or self._pending is not None or not self._inbox.empty()):
            await asyncio.sleep(0.005)

    def _emit(self, kind: str, **data) -> None:
        self.runtime._emit(AgentEvent(self.id, kind, data, request_id=self._request_id))

    def _set(self, status: AgentStatus, **data) -> None:
        if self.status == 'stopped':
            return
        self.status = status
        self._emit('status', status=status, **data)

    async def _run(self) -> None:
        if self._hold:
            kind, details = self._hold
            if not await self._limit(kind, details):
                await self.runtime.stop(self.id)
                return
        while self.alive:
            first = self._pending or await self._inbox.get()
            self._pending = None
            batch = [first]
            while not self._inbox.empty():
                item = self._inbox.get_nowait()
                if first.request_id is not None or item.request_id is not None:
                    self._pending = item
                    break
                batch.append(item)
            self._request_id = first.request_id
            # A user's message continues the caller's trace. Delegated, scheduled and
            # reported work runs in its own trace, linked to the one that caused it.
            delegated = self.parent_id is not None or first.role == 'event'
            tokens = self.tokens
            # Reports to the supervisor are sent inside the step, so they carry this trace.
            with span('agent.turn', parent=None if delegated else first.trace,
                      link=first.trace if delegated else None, logger=log, agent_id=self.id,
                      context_id=self.context_id, request_id=first.request_id, profile=self.profile.id,
                      inputs=len(batch), sender=first.sender) as step:
                try:
                    final = await self._turn(batch)
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    step.fail(getattr(error, 'code', None) or 'turn_failed', error)
                    self._emit('error', code=getattr(error, 'code', type(error).__name__), message=str(error))
                    self.runtime._turn_failed(self, error)
                else:
                    self.runtime._turn_finished(self, final, batch)
                finally:
                    step.set(tokens=self.tokens - tokens)
            self._set('idle')
            self._request_id = None

    async def _limit(self, kind: str, details: Mapping[str, Any]) -> bool:
        self._decision = asyncio.get_running_loop().create_future()
        self.paused_for = kind
        self._set('paused', reason=kind)
        self.runtime._limit_reached(self, kind, details)
        try:
            return await self._decision
        finally:
            self._decision, self.paused_for = None, None
            self._set('working')

    async def _turn(self, batch: Sequence[Inbound]) -> str | None:
        self._set('working')
        contexts = self.runtime.contexts
        new = [NewEntry(item.role, item.content, author=item.sender,
                        data={**item.data, **({'request_id': item.request_id} if item.request_id else {})})
               for item in batch if not item.recorded]
        if new:
            await contexts.append(self.context_id, new, agent_id=self.id)
        guidance = '\n\n'.join(item.guidance for item in batch if item.guidance) or None
        query = batch[-1].content
        policy, model = self.profile.context, self.profile.model
        steps, allowed = 0, self.limits.max_steps
        while True:
            if allowed is not None and steps >= allowed:
                if not await self._limit('max_steps', {'steps': steps}):
                    return None
                allowed += self.limits.max_steps
            if self._token_budget is not None and self.tokens >= self._token_budget:
                if not await self._limit('max_tokens', {'tokens': self.tokens}):
                    return None
                self._token_budget += self.limits.max_tokens
            window = await assemble(contexts, self.context_id, budget=policy.budget,
                                    query=query if policy.recall else None,
                                    topic_index=policy.topic_index, memories=policy.memories)
            instructions = '\n\n'.join(filter(None, (
                self.profile.instructions, self.runtime.tool_guidance(self))))
            handle = self.runtime.neural.infer(TextGeneration(
                self.runtime.connection(model.connection), model.model,
                render_window(instructions, window, guidance),
                self.runtime.tool_specs(self), settings=model.settings))
            try:
                async for event in handle.events():
                    if isinstance(event, InferenceDelta) and isinstance(event.delta, str):
                        self._emit('delta', text=event.delta)
            except ObserverLagged:
                pass
            except asyncio.CancelledError:
                handle.cancel()
                raise
            message = await handle.result()
            steps += 1
            self.tokens += window.tokens + estimate_tokens(message.content)
            content = message.content
            if NO_FOLLOW_UP in content:
                content = content.replace(NO_FOLLOW_UP, '').strip()
                if not message.tool_calls and not content:
                    self._emit('message', text='', silent=True, final=True)
                    return None
            calls = [{'id': call.id, 'name': call.name, 'arguments': dict(call.arguments),
                      'provider_data': dict(call.provider_data)} for call in message.tool_calls]
            if content or calls:
                await contexts.append(self.context_id, [NewEntry(
                    'assistant', content, author=self.id, data={'tool_calls': calls} if calls else {})],
                    agent_id=self.id)
            if content:
                self._emit('message', text=content, final=not calls)
            if not calls:
                return content or None
            for call in message.tool_calls:
                self._emit('tool_call', id=call.id, name=call.name, arguments=dict(call.arguments))
                result = await self.runtime.call_tool(self, call, inputs=batch)
                await contexts.append(self.context_id, [NewEntry('tool', result.content, author=self.id, data={
                    'tool_call_id': call.id, 'name': call.name, 'is_error': result.is_error, 'code': result.code})],
                    agent_id=self.id)
                self._emit('tool_result', id=call.id, name=call.name, is_error=result.is_error, code=result.code,
                           content=result.content)
                if self._after_tool is not None:
                    action, self._after_tool = self._after_tool, None
                    await action()
                    if not self.alive:
                        return None
