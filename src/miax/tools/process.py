"""Shell process tools for agents: run commands, follow output, send input, stop.

Each call returns within the Tool Engine deadline. A command still running
after ``wait_seconds`` keeps running in the background; read it later with
``read_process``. Build, install and compile work fits this model.
"""

import asyncio
from dataclasses import dataclass, field
import itertools
import os
from pathlib import Path
import signal

from .boundary import FolderTrust
from .engine import NativeTools, ToolHints, ToolResult

MAX_OUTPUT = 12000
RETAINED = 1_000_000


@dataclass
class _Job:
    id: str
    command: str
    cwd: Path
    process: asyncio.subprocess.Process
    output: bytearray = field(default_factory=bytearray)
    discarded: int = 0
    cursor: int = 0
    reader: asyncio.Task | None = None
    changed: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def total(self) -> int:
        return self.discarded + len(self.output)

    def append(self, chunk: bytes) -> None:
        self.output.extend(chunk)
        if len(self.output) > RETAINED:
            excess = len(self.output) - RETAINED
            del self.output[:excess]
            self.discarded += excess
        self.changed.set()


class ProcessTools:
    """A tool provider owning the processes it starts; ``aclose`` stops them all."""

    guidance = (
        'A shell tool is not an operating-system sandbox. Never use scripts, alternate commands or indirect '
        'paths to bypass a tool refusal. Confirmation flags are claims about actual user consent, not permission '
        'to approve your own actions. Keep consequential actions explicit and inspect the effective repository '
        'and destination ref before publishing. Folder write access does not confer Git branch ownership. '
        'Follow running processes to completion and report their actual result.'
    )

    def __init__(self, boundary: FolderTrust, *, id: str = 'miax.tools.process', max_wait: float = 25,
                 environment: dict[str, str] | None = None):
        self.id = id
        self.boundary = boundary
        self.max_wait = max_wait
        self.environment = environment
        self._jobs: dict[str, _Job] = {}
        self._ids = itertools.count(1)
        self._tools = self._build()

    def tools(self):
        return self._tools.tools()

    async def invoke(self, name, arguments):
        return await self._tools.invoke(name, arguments)

    def _build(self) -> NativeTools:
        tools = NativeTools(self.id)
        wait = {'type': 'number', 'minimum': 0, 'maximum': self.max_wait,
                'description': f'Seconds to wait for completion before returning (up to {self.max_wait:g}).'}
        job = {'type': 'string', 'description': 'Process id returned by run_command.'}

        tools.tool('run_command',
                   'Run a shell command (zsh/bash syntax) for building, installing, testing, git and other work. '
                   'If it is still running after wait_seconds, it continues in the background; follow it with '
                   'read_process.',
                   {'type': 'object', 'additionalProperties': False, 'required': ['command'], 'properties': {
                       'command': {'type': 'string'},
                       'cwd': {'type': 'string', 'description': 'Working directory; defaults to the workspace.'},
                       'wait_seconds': wait,
                       'confirmed': {'type': 'boolean',
                                     'description': 'Set to true only after the user confirmed this action.'}}},
                   hints=ToolHints(open_world=True))(self.run_command)
        tools.tool('read_process', 'Read new output from a process and whether it has finished.',
                   {'type': 'object', 'additionalProperties': False, 'required': ['process_id'], 'properties': {
                       'process_id': job, 'wait_seconds': wait}}, hints=ToolHints(read_only=True))(self.read_process)
        tools.tool('write_process', 'Send text to a running process on its standard input.',
                   {'type': 'object', 'additionalProperties': False, 'required': ['process_id', 'text'],
                    'properties': {'process_id': job, 'text': {'type': 'string'}}})(self.write_process)
        tools.tool('stop_process', 'Stop a running process and everything it started.',
                   {'type': 'object', 'additionalProperties': False, 'required': ['process_id'],
                    'properties': {'process_id': job}})(self.stop_process)
        tools.tool('list_processes', 'List processes started by these tools.',
                   hints=ToolHints(read_only=True))(self.list_processes)
        return tools

    async def run_command(self, command: str, cwd: str | None = None, wait_seconds: float = 10,
                          confirmed: bool = False):
        directory = self.boundary.resolve(cwd) if cwd else self.boundary.default
        if not directory.is_dir():
            return ToolResult(f'{directory} is not a directory.', True)
        check = self.boundary.check_command(command, directory)
        if check and not (confirmed and check.code == 'confirm'):
            return ToolResult(check.message, code='denied')
        environment = {**os.environ, **(self.environment or {})}
        process = await asyncio.create_subprocess_shell(
            command, cwd=directory, env=environment, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, start_new_session=True)
        job = _Job(f'p{next(self._ids)}', command, directory, process)
        job.reader = asyncio.create_task(self._read(job))
        self._jobs[job.id] = job
        return await self._report(job, wait_seconds)

    async def read_process(self, process_id: str, wait_seconds: float = 0):
        job = self._jobs.get(process_id)
        if job is None:
            return ToolResult(f'Unknown process {process_id}.', True)
        return await self._report(job, wait_seconds)

    async def write_process(self, process_id: str, text: str):
        job = self._jobs.get(process_id)
        if job is None or job.process.returncode is not None or job.process.stdin is None:
            return ToolResult(f'Process {process_id} is not running.', True)
        job.process.stdin.write(text.encode())
        await job.process.stdin.drain()
        return await self._report(job, 1)

    async def stop_process(self, process_id: str):
        job = self._jobs.get(process_id)
        if job is None:
            return ToolResult(f'Unknown process {process_id}.', True)
        await self._stop(job)
        return await self._report(job, 0)

    def list_processes(self):
        return [{'process_id': job.id, 'command': job.command, 'cwd': str(job.cwd),
                 'exit_code': job.process.returncode} for job in self._jobs.values()]

    async def aclose(self) -> None:
        await asyncio.gather(*(self._stop(job) for job in self._jobs.values()), return_exceptions=True)

    async def _read(self, job: _Job) -> None:
        assert job.process.stdout is not None
        while chunk := await job.process.stdout.read(65536):
            job.append(chunk)
        await job.process.wait()
        job.changed.set()

    async def _report(self, job: _Job, wait_seconds: float) -> dict:
        deadline = min(max(wait_seconds, 0), self.max_wait)
        if job.reader is not None and not job.reader.done() and deadline:
            await asyncio.wait({job.reader}, timeout=deadline)
        start = max(job.cursor, job.discarded)
        skipped = start - job.cursor
        chunk = bytes(job.output[start - job.discarded:])
        shown = chunk[-MAX_OUTPUT:] if len(chunk) > MAX_OUTPUT else chunk
        omitted = skipped + len(chunk) - len(shown)
        job.cursor = job.total
        finished = job.reader is not None and job.reader.done()
        return {'process_id': job.id, 'running': not finished,
                'exit_code': job.process.returncode if finished else None,
                'output': shown.decode('utf-8', errors='replace'),
                'omitted_bytes': omitted}

    async def _stop(self, job: _Job) -> None:
        if job.process.returncode is None:
            for sent in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(job.process.pid, sent)
                except ProcessLookupError:
                    break
                try:
                    await asyncio.wait_for(job.process.wait(), 3)
                    break
                except TimeoutError:
                    continue
        if job.reader is not None:
            await asyncio.wait({job.reader}, timeout=3)
