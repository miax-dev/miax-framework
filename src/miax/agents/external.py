"""External agents: other agent products driven through adapters.

An external agent joins the runtime's agent tree like any other agent. Its progress
and result are mirrored into a context owned by the context service and into a
work-board item, and its final result is reported to the agent that started it.
"""

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import logging
import os
from typing import TYPE_CHECKING, Any, Literal, Protocol

from miax.context import NewEntry
from miax.context.records import now
from miax.observe import guard_task, span, use

from .agent import AgentEvent, AgentInfo, Inbound
from .profiles import AdvisoryLimits, AgentProfile, ModelChoice

if TYPE_CHECKING:
    from .runtime import AgentRuntime

log = logging.getLogger(__name__)

MAX_MIRRORED = 4000


@dataclass(frozen=True)
class ExternalEvent:
    kind: Literal['session', 'text', 'tool', 'result', 'error']
    text: str = ''
    data: Mapping[str, Any] = field(default_factory=dict)


class ExternalAgentAdapter(Protocol):
    id: str
    name: str
    description: str

    def run(self, task: str, *, session: str | None = None, cwd: str | None = None
            ) -> AsyncIterator[ExternalEvent]: ...


type CommandBuilder = Callable[[str, str | None], Sequence[str]]
type LineParser = Callable[[Mapping[str, Any]], Iterable[ExternalEvent]]


class CommandAgent:
    """Runs a command per turn and parses its JSON-lines output. Non-JSON lines become text."""

    def __init__(self, id: str, name: str, command: CommandBuilder, parse: LineParser, *, description: str = '',
                 cwd: str | None = None, env: Mapping[str, str] | None = None, allow_cwd: bool = False):
        self.id, self.name, self.description = id, name, description
        self.command, self.parse, self.cwd, self.env, self.allow_cwd = command, parse, cwd, dict(env or {}), allow_cwd

    async def run(self, task: str, *, session: str | None = None, cwd: str | None = None
                  ) -> AsyncIterator[ExternalEvent]:
        if cwd and not self.allow_cwd:
            yield ExternalEvent('error', f'{self.name} does not accept a working directory.')
            return
        argv = list(self.command(task, session))
        try:
            process = await asyncio.create_subprocess_exec(
                *argv, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, cwd=cwd or self.cwd, env={**os.environ, **self.env},
                limit=16 * 1024 * 1024)
        except OSError as error:
            yield ExternalEvent('error', f'Could not start {argv[0]}: {error}')
            return
        errors: deque[str] = deque(maxlen=20)

        async def drain():
            async for line in process.stderr:
                errors.append(line.decode(errors='replace').rstrip())

        stderr = asyncio.create_task(drain())
        try:
            async for raw in process.stdout:
                line = raw.decode(errors='replace').strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    yield ExternalEvent('text', line)
                    continue
                if isinstance(item, Mapping):
                    for event in self.parse(item):
                        yield event
            code = await process.wait()
            await stderr
            if code != 0:
                yield ExternalEvent('error', '\n'.join(errors) or f'{argv[0]} exited with {code}.', {'exit_code': code})
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 5)
                except asyncio.TimeoutError:
                    process.kill()
            stderr.cancel()


def parse_claude_code(item: Mapping[str, Any]) -> Iterable[ExternalEvent]:
    kind = item.get('type')
    if kind == 'system' and item.get('subtype') == 'init' and item.get('session_id'):
        yield ExternalEvent('session', item['session_id'])
    elif kind == 'assistant':
        for block in (item.get('message') or {}).get('content') or ():
            if block.get('type') == 'text' and block.get('text'):
                yield ExternalEvent('text', block['text'])
            elif block.get('type') == 'tool_use':
                yield ExternalEvent('tool', block.get('name', 'tool'), {'input': block.get('input')})
    elif kind == 'result':
        if item.get('session_id'):
            yield ExternalEvent('session', item['session_id'])
        if item.get('is_error'):
            yield ExternalEvent('error', str(item.get('result') or item.get('subtype') or 'failed'))
        else:
            yield ExternalEvent('result', str(item.get('result') or ''), {
                key: item[key] for key in ('total_cost_usd', 'num_turns', 'duration_ms') if key in item})


def parse_codex(item: Mapping[str, Any]) -> Iterable[ExternalEvent]:
    kind = item.get('type')
    if kind == 'thread.started' and item.get('thread_id'):
        yield ExternalEvent('session', item['thread_id'])
    elif kind == 'item.completed':
        entry = item.get('item') or {}
        entry_type = entry.get('type')
        if entry_type == 'agent_message':
            yield ExternalEvent('text', entry.get('text', ''))
        elif entry_type == 'command_execution':
            yield ExternalEvent('tool', 'command', {'command': entry.get('command'),
                                                    'exit_code': entry.get('exit_code')})
        elif entry_type in ('file_change', 'mcp_tool_call', 'web_search'):
            yield ExternalEvent('tool', entry_type, {key: value for key, value in entry.items()
                                                     if key not in ('id', 'type')})
    elif kind == 'turn.completed':
        yield ExternalEvent('result', '', {'usage': item.get('usage')})
    elif kind == 'turn.failed':
        yield ExternalEvent('error', str((item.get('error') or {}).get('message') or 'Turn failed.'))
    elif kind == 'error':
        yield ExternalEvent('error', str(item.get('message') or 'Codex reported an error.'))


def parse_openhands(item: Mapping[str, Any]) -> Iterable[ExternalEvent]:
    kind = item.get('type')
    if kind == 'action':
        if item.get('action') == 'finish':
            yield ExternalEvent('result', str(item.get('message') or item.get('final_thought') or ''))
        elif item.get('action') == 'message':
            yield ExternalEvent('text', str(item.get('content') or item.get('message') or ''))
        else:
            yield ExternalEvent('tool', str(item.get('action') or 'action'),
                                {key: value for key, value in item.items() if key not in ('type', 'action')})
    elif kind == 'observation':
        yield ExternalEvent('tool', 'observation', {'content': str(item.get('content', ''))[:MAX_MIRRORED]})
    elif kind == 'error':
        yield ExternalEvent('error', str(item.get('message') or item.get('content') or 'OpenHands error.'))


def claude_code(*, executable: str = 'claude', arguments: Sequence[str] = (), **options) -> CommandAgent:
    def command(task, session):
        return [executable, '-p', task, '--output-format', 'stream-json', '--verbose',
                *(('--resume', session) if session else ()), *arguments]
    return CommandAgent('claude-code', 'Claude Code', command, parse_claude_code,
                        description='Anthropic Claude Code coding agent.', **options)


def codex(*, executable: str = 'codex', arguments: Sequence[str] = (), **options) -> CommandAgent:
    def command(task, session):
        if session:
            return [executable, 'exec', 'resume', session, '--json', *arguments, task]
        return [executable, 'exec', '--json', *arguments, task]
    return CommandAgent('codex', 'Codex', command, parse_codex, description='OpenAI Codex coding agent.', **options)


def openhands(*, executable: str = 'openhands', arguments: Sequence[str] = (), **options) -> CommandAgent:
    """The legacy OpenHands CLI; headless mode approves every action, so sandbox it."""
    def command(task, session):
        return [executable, '--headless', '--json', *arguments, '-t', task]
    return CommandAgent('openhands', 'OpenHands', command, parse_openhands,
                        description='OpenHands software agent (headless CLI).', **options)


def _summary(event: ExternalEvent) -> str:
    detail = json.dumps(dict(event.data), ensure_ascii=False, default=str) if event.data else ''
    return f'{event.text} {detail}'.strip()[:MAX_MIRRORED]


class ExternalAgent:
    """Presents an adapter as an agent in the runtime's tree."""

    def __init__(self, runtime: 'AgentRuntime', id: str, adapter: ExternalAgentAdapter, context_id: str, *,
                 parent_id: str | None, depth: int, work_item_id: str | None, cwd: str | None = None,
                 origin_request_id: str | None = None):
        self.runtime, self.id, self.adapter, self.context_id = runtime, id, adapter, context_id
        self.parent_id, self.depth, self.work_item_id, self.cwd = parent_id, depth, work_item_id, cwd
        self.origin_request_id = origin_request_id
        self.profile = AgentProfile(f'external:{adapter.id}', adapter.name, adapter.description or adapter.name,
                                    ModelChoice('external', adapter.id), can_spawn=False)
        self.limits = AdvisoryLimits(max_steps=None)
        self.children: list[str] = []
        self.status = 'idle'
        self.session: str | None = None
        self.tokens = 0
        self.paused_for = None
        self.created_at = now()
        self._inbox: asyncio.Queue[Inbound] = asyncio.Queue()
        self._pending: Inbound | None = None
        self._request_id: str | None = None
        self._task: asyncio.Task | None = None

    @property
    def info(self) -> AgentInfo:
        return AgentInfo(self.id, self.profile.id, self.profile.name, self.status, self.parent_id, self.depth,
                         self.context_id, tuple(self.children), self.tokens, None, self.created_at)

    @property
    def alive(self) -> bool:
        return self.status != 'stopped'

    def start(self, *, hold=None) -> None:
        with use(None):
            self._task = guard_task(asyncio.create_task(self._run(), name=f'miax-external:{self.id}'), logger=log)

    def send(self, inbound: Inbound) -> None:
        self._inbox.put_nowait(inbound)

    def decide(self, proceed: bool) -> bool:
        return False

    async def idle(self) -> None:
        while self.alive and (self.status != 'idle' or self._pending is not None or not self._inbox.empty()):
            await asyncio.sleep(0.005)

    async def stop(self) -> None:
        if self.status == 'stopped':
            return
        self._set('stopped')
        if self._task and self._task is not asyncio.current_task():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass

    def _set(self, status: str) -> None:
        if self.status != 'stopped':
            self.status = status
            self._emit('status', status=status)

    def _emit(self, kind: str, **data) -> None:
        self.runtime._emit(AgentEvent(self.id, kind, data, request_id=self._request_id))

    async def _append(self, role: str, content: str, **data) -> None:
        await self.runtime.contexts.append(self.context_id, [NewEntry(role, content, author=self.id, data=data)],
                                           agent_id=self.id)

    async def _run(self) -> None:
        while True:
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
            with span('agent.turn', parent=None if self.parent_id or first.role == 'event' else first.trace,
                      link=first.trace if self.parent_id or first.role == 'event' else None, logger=log,
                      agent_id=self.id, context_id=self.context_id, request_id=first.request_id,
                      adapter=self.adapter.id, inputs=len(batch), sender=first.sender) as step:
                await self._turn(batch, step)
            self._set('idle')
            self._request_id = None

    async def _turn(self, batch, step) -> None:
        self._set('working')
        new = [NewEntry(item.role, item.content, author=item.sender,
                        data={**item.data, **({'request_id': item.request_id} if item.request_id else {})})
               for item in batch if not item.recorded]
        if new:
            await self.runtime.contexts.append(self.context_id, new, agent_id=self.id)
        await self._work(status='in_progress')
        final, failure, last = None, None, None
        try:
            async for event in self.adapter.run('\n\n'.join(item.content for item in batch),
                                                session=self.session, cwd=self.cwd):
                if event.kind == 'session':
                    self.session = event.text
                elif event.kind == 'text' and event.text:
                    last = event.text
                    await self._append('assistant', event.text)
                    self._emit('message', text=event.text, final=False)
                elif event.kind == 'tool':
                    await self._append('event', _summary(event), external_tool=event.text)
                    self._emit('tool_call', name=event.text, arguments=dict(event.data))
                elif event.kind == 'result':
                    final = event.text or last
                    if event.text and event.text != last:
                        await self._append('assistant', event.text, result=True)
                elif event.kind == 'error':
                    failure = event.text
                    await self._append('event', f'Error: {event.text}', error=True)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            step.fail(getattr(error, 'code', None) or 'external_agent_failed', error)
            failure = str(error)
        if failure and not final:
            if step.outcome == 'ok':
                step.fail('external_agent_failed')
            self._emit('error', message=failure)
            await self._work(status='blocked', note=failure[:MAX_MIRRORED])
            self.runtime._turn_failed(self, RuntimeError(failure))
        else:
            final = final or last
            self._emit('message', text=final or '', final=True)
            await self._work(status='done', result=(final or '')[:MAX_MIRRORED])
            self.runtime._turn_finished(self, final, batch)

    async def _work(self, **changes) -> None:
        if self.work_item_id:
            try:
                await self.runtime.update_work(self.work_item_id, by=self.id, notify=False, **changes)
            except Exception:
                log.exception('Updating work item for %s failed', self.id, extra={'event': 'agent.work_failed'})
