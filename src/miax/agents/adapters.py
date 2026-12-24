"""Adapters for delegated agents: other agent products driven through their command lines.

An adapter runs one instruction and yields what the agent does as ``AgentOutput``.
``Agents`` runs each instruction as a task and keeps the transcript.
"""

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import logging
import os
import shutil
from typing import Any, Literal, Protocol, runtime_checkable

log = logging.getLogger(__name__)

MAX_MIRRORED = 4000


@dataclass(frozen=True)
class AgentOutput:
    """One thing a delegated agent did: its ``session`` id, ``text``, a ``tool`` use, its ``result`` or an ``error``."""

    kind: Literal['session', 'text', 'tool', 'result', 'error']
    text: str = ''
    data: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class Agent(Protocol):
    """A worker Roscoe can delegate to. ``session`` continues an earlier run."""

    id: str
    name: str
    description: str

    def available(self) -> bool: ...

    def run(self, instruction: str, *, session: str | None = None, cwd: str | None = None, model: str | None = None
            ) -> AsyncIterator[AgentOutput]: ...


type CommandBuilder = Callable[[str, str | None, str | None], Sequence[str]]
type LineParser = Callable[[Mapping[str, Any]], Iterable[AgentOutput]]


class CommandAgent:
    """Runs a command per instruction and parses its JSON-lines output. Non-JSON lines become text."""

    def __init__(self, id: str, name: str, command: CommandBuilder, parse: LineParser, *, description: str = '',
                 executable: str | None = None, cwd: str | None = None, env: Mapping[str, str] | None = None,
                 allow_cwd: bool = False, supports_model_selection: bool = False):
        self.id, self.name, self.description = id, name, description
        self.command, self.parse, self.cwd, self.env, self.allow_cwd = command, parse, cwd, dict(env or {}), allow_cwd
        self.executable = executable
        self.supports_model_selection = supports_model_selection

    def available(self) -> bool:
        """Whether the command can be found. An adapter without a known executable is assumed available."""
        return self.executable is None or shutil.which(self.executable) is not None

    async def run(self, task: str, *, session: str | None = None, cwd: str | None = None, model: str | None = None
                  ) -> AsyncIterator[AgentOutput]:
        if cwd and not self.allow_cwd:
            yield AgentOutput('error', f'{self.name} does not accept a working directory.')
            return
        if model is not None and not self.supports_model_selection:
            yield AgentOutput('error', f'{self.name} does not support selecting a model.')
            return
        argv = list(self.command(task, session, model))
        try:
            process = await asyncio.create_subprocess_exec(
                *argv, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, cwd=cwd or self.cwd, env={**os.environ, **self.env},
                limit=16 * 1024 * 1024)
        except OSError as error:
            yield AgentOutput('error', f'Could not start {argv[0]}: {error}')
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
                    yield AgentOutput('text', line)
                    continue
                if isinstance(item, Mapping):
                    for event in self.parse(item):
                        yield event
            code = await process.wait()
            await stderr
            if code != 0:
                yield AgentOutput('error', '\n'.join(errors) or f'{argv[0]} exited with {code}.', {'exit_code': code})
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 5)
                except asyncio.TimeoutError:
                    process.kill()
            stderr.cancel()


def parse_claude_code(item: Mapping[str, Any]) -> Iterable[AgentOutput]:
    kind = item.get('type')
    if kind == 'system' and item.get('subtype') == 'init' and item.get('session_id'):
        yield AgentOutput('session', item['session_id'])
    elif kind == 'assistant':
        for block in (item.get('message') or {}).get('content') or ():
            if block.get('type') == 'text' and block.get('text'):
                yield AgentOutput('text', block['text'])
            elif block.get('type') == 'tool_use':
                yield AgentOutput('tool', block.get('name', 'tool'), {'input': block.get('input')})
    elif kind == 'result':
        if item.get('session_id'):
            yield AgentOutput('session', item['session_id'])
        if item.get('is_error'):
            yield AgentOutput('error', str(item.get('result') or item.get('subtype') or 'failed'))
        else:
            yield AgentOutput('result', str(item.get('result') or ''), {
                key: item[key] for key in ('total_cost_usd', 'num_turns', 'duration_ms') if key in item})


def parse_codex(item: Mapping[str, Any]) -> Iterable[AgentOutput]:
    kind = item.get('type')
    if kind == 'thread.started' and item.get('thread_id'):
        yield AgentOutput('session', item['thread_id'])
    elif kind == 'item.completed':
        entry = item.get('item') or {}
        entry_type = entry.get('type')
        if entry_type == 'agent_message':
            yield AgentOutput('text', entry.get('text', ''))
        elif entry_type == 'command_execution':
            yield AgentOutput('tool', 'command', {'command': entry.get('command'),
                                                    'exit_code': entry.get('exit_code')})
        elif entry_type in ('file_change', 'mcp_tool_call', 'web_search'):
            yield AgentOutput('tool', entry_type, {key: value for key, value in entry.items()
                                                     if key not in ('id', 'type')})
    elif kind == 'turn.completed':
        yield AgentOutput('result', '', {'usage': item.get('usage')})
    elif kind == 'turn.failed':
        yield AgentOutput('error', str((item.get('error') or {}).get('message') or 'Turn failed.'))
    elif kind == 'error':
        yield AgentOutput('error', str(item.get('message') or 'Codex reported an error.'))


def parse_openhands(item: Mapping[str, Any]) -> Iterable[AgentOutput]:
    kind = item.get('type')
    if kind == 'action':
        if item.get('action') == 'finish':
            yield AgentOutput('result', str(item.get('message') or item.get('final_thought') or ''))
        elif item.get('action') == 'message':
            yield AgentOutput('text', str(item.get('content') or item.get('message') or ''))
        else:
            yield AgentOutput('tool', str(item.get('action') or 'action'),
                                {key: value for key, value in item.items() if key not in ('type', 'action')})
    elif kind == 'observation':
        yield AgentOutput('tool', 'observation', {'content': str(item.get('content', ''))[:MAX_MIRRORED]})
    elif kind == 'error':
        yield AgentOutput('error', str(item.get('message') or item.get('content') or 'OpenHands error.'))


def parse_copilot(item: Mapping[str, Any]) -> Iterable[AgentOutput]:
    kind, data = item.get('type'), item.get('data') or {}
    if item.get('ephemeral') or not isinstance(data, Mapping):
        return
    if kind == 'session.start' and data.get('sessionId'):
        yield AgentOutput('session', str(data['sessionId']))
    elif kind == 'assistant.message':
        for request in data.get('toolRequests') or ():
            if isinstance(request, Mapping):
                yield AgentOutput('tool', str(request.get('name') or 'tool'), {'arguments': request.get('arguments')})
        if data.get('content'):
            yield AgentOutput('text', str(data['content']))
    elif kind == 'session.error':
        yield AgentOutput('error', str(data.get('message') or 'Copilot reported an error.'))
    elif kind == 'result':
        yield AgentOutput('result', '')


def claude_code(*, executable: str = 'claude', arguments: Sequence[str] = (), **options) -> CommandAgent:
    def command(task, session, model):
        return [executable, '-p', task, '--output-format', 'stream-json', '--verbose',
                *(('--resume', session) if session else ()), *((f'--model={model}',) if model else ()), *arguments]
    return CommandAgent('claude-code', 'Claude Code', command, parse_claude_code,
                        description='Anthropic Claude Code coding agent.', executable=executable,
                        supports_model_selection=True, **options)


def codex(*, executable: str = 'codex', arguments: Sequence[str] = (), **options) -> CommandAgent:
    def command(task, session, model):
        chosen = (f'--model={model}',) if model else ()
        if session:
            return [executable, 'exec', 'resume', session, '--json', *chosen, *arguments, task]
        return [executable, 'exec', '--json', *chosen, *arguments, task]
    return CommandAgent('codex', 'Codex', command, parse_codex, description='OpenAI Codex coding agent.',
                        executable=executable, supports_model_selection=True, **options)


def openhands(*, executable: str = 'openhands', arguments: Sequence[str] = (), **options) -> CommandAgent:
    """The legacy OpenHands CLI; headless mode approves every action, so sandbox it."""
    def command(task, session, model):
        return [executable, '--headless', '--json', *arguments, '-t', task]
    return CommandAgent('openhands', 'OpenHands', command, parse_openhands,
                        description='OpenHands software agent (headless CLI).', executable=executable, **options)


def copilot_cli(*, executable: str = 'copilot', arguments: Sequence[str] = ('--allow-all-tools',),
                **options) -> CommandAgent:
    """GitHub Copilot CLI in prompt mode. A non-interactive run cannot ask, so tool permission is granted up front."""
    def command(task, session, model):
        return [executable, '-p', task, '--output-format', 'json', *(('--resume', session) if session else ()),
                *((f'--model={model}',) if model else ()), *arguments]
    return CommandAgent('copilot', 'GitHub Copilot CLI', command, parse_copilot,
                        description='GitHub Copilot CLI coding agent.', executable=executable,
                        supports_model_selection=True, **options)
