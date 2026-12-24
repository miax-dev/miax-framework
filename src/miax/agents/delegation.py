"""Delegations: instructions given to agents, each run as a task, with a kept transcript."""

from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
import json
import logging
from typing import Any, Literal
from uuid import uuid4

from miax.observe import span
from miax.tasks import TaskControl, TaskEngine, TaskError, TaskEvent, TaskStatus

from .adapters import MAX_MIRRORED, Agent, AgentOutput

log = logging.getLogger(__name__)

AGENTS = 'miax.agents/1'
TRANSCRIPT_LIMIT = 500


class AgentError(Exception):
    """A refused agents operation: ``unknown_agent``, ``unavailable``, ``unknown_delegation`` or ``agent_failed``."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AgentInfo:
    id: str
    name: str
    description: str
    available: bool
    supports_model_selection: bool = False
    supports_model_requirements: bool = False


@dataclass(frozen=True)
class ModelNeeds:
    """What a delegation's model must be good at, for agents that choose their own model.

    ``task_area`` names the kind of work (for example ``coding``); ``minimum_strength``
    is the lowest acceptable quality estimate, from 0 to 1.
    """

    task_area: str | None = None
    minimum_strength: float | None = None

    def __post_init__(self):
        if self.task_area is not None and (
                not isinstance(self.task_area, str) or not self.task_area.strip() or len(self.task_area) > 64
                or any(ord(char) < 32 or ord(char) == 127 for char in self.task_area)):
            raise AgentError('invalid_model', 'A task area must be a short name.')
        if self.minimum_strength is not None and (
                isinstance(self.minimum_strength, bool) or not isinstance(self.minimum_strength, (int, float))
                or not 0 <= self.minimum_strength <= 1):
            raise AgentError('invalid_model', 'Minimum strength must be between 0 and 1.')


@dataclass(frozen=True)
class Delegation:
    """Work given to an agent. ``task_id`` is the task running or last run for it."""

    id: str
    agent: str
    title: str
    task_id: str
    status: TaskStatus
    session: str | None = None
    parent_task: str | None = None
    conversation: str | None = None
    result: str | None = None
    error: str | None = None
    cwd: str | None = None
    started_at: datetime | None = None
    model: str | None = None
    approval_required: bool = False
    needs: ModelNeeds | None = None

    @property
    def running(self) -> bool:
        return self.status in ('queued', 'running', 'paused')


@dataclass(frozen=True)
class TranscriptEntry:
    role: Literal['instruction', 'text', 'tool', 'result', 'error']
    text: str
    at: datetime
    data: Mapping[str, Any]


type DelegationListener = Callable[[Delegation], None]


def _now() -> datetime:
    return datetime.now(UTC)


def _summary(output: AgentOutput) -> str:
    detail = json.dumps(dict(output.data), ensure_ascii=False, default=str) if output.data else ''
    return f'{output.text} {detail}'.strip()[:MAX_MIRRORED]


class Agents:
    """The agents Roscoe can delegate to, and the delegations given to them.

    Each instruction runs as an ``agent`` task in the Task Engine, so it is listed
    and stopped like any other work. Listeners hear when a delegation finishes, so
    its result can be reported where it was asked for.
    """

    def __init__(self, tasks: TaskEngine, agents: Iterable[Agent] = (), *, transcript_limit: int = TRANSCRIPT_LIMIT,
                 requires_approval: Callable[[Agent, str | None], bool] | None = None):
        self.tasks = tasks
        self._agents: dict[str, Agent] = {}
        self._delegations: dict[str, Delegation] = {}
        self._transcripts: dict[str, deque[TranscriptEntry]] = {}
        self._by_task: dict[str, str] = {}
        self._listeners: list[DelegationListener] = []
        self._limit = transcript_limit
        self._requires_approval = requires_approval
        self._unsubscribe = tasks.subscribe(self._task_event)
        for agent in agents:
            self.add(agent)

    # Agents

    def add(self, agent: Agent) -> None:
        if not isinstance(agent, Agent):
            raise TypeError('An agent needs an id, name, description, available() and run().')
        self._agents[agent.id] = agent

    def remove(self, agent_id: str) -> None:
        self._agents.pop(agent_id, None)

    def agent(self, agent_id: str) -> Agent:
        agent = self._agents.get(agent_id)
        if agent is None:
            raise AgentError('unknown_agent', f'Unknown agent {agent_id}.')
        return agent

    def available(self, *, include_unavailable: bool = False) -> tuple[AgentInfo, ...]:
        infos = []
        for agent in self._agents.values():
            try:
                ready = bool(agent.available())
            except Exception:
                log.exception('Checking agent %s failed', agent.id, extra={'event': 'agent.check_failed'})
                ready = False
            if ready or include_unavailable:
                infos.append(AgentInfo(agent.id, agent.name, agent.description, ready,
                                       bool(getattr(agent, 'supports_model_selection', False)),
                                       bool(getattr(agent, 'supports_model_requirements', False))))
        return tuple(infos)

    # Delegations

    def subscribe(self, listener: DelegationListener) -> Callable[[], None]:
        """Hear about each delegation when its run finishes."""
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def delegate(self, agent_id: str, instruction: str, *, title: str | None = None, cwd: str | None = None,
                 parent_task: str | None = None, conversation: str | None = None,
                 owner: str | None = None, model: str | None = None,
                 needs: ModelNeeds | None = None) -> Delegation:
        agent = self.agent(agent_id)
        if not agent.available():
            raise AgentError('unavailable', f'{agent.name} is not available on this device.')
        if not isinstance(instruction, str) or not instruction.strip():
            raise AgentError('invalid_instruction', 'A delegation needs an instruction.')
        if model is not None and needs is not None:
            raise AgentError('invalid_model', 'Give either an exact model or model needs, not both.')
        if model is not None:
            if (not isinstance(model, str) or not model or model != model.strip() or len(model) > 256
                    or any(ord(char) < 32 or ord(char) == 127 for char in model)):
                raise AgentError('invalid_model', 'A model must be a non-empty name of at most 256 characters.')
            if not getattr(agent, 'supports_model_selection', False):
                raise AgentError('model_unsupported', f'{agent.name} does not support selecting a model.')
        if needs is not None:
            if not isinstance(needs, ModelNeeds):
                raise AgentError('invalid_model', 'Model needs must be a ModelNeeds value.')
            if not getattr(agent, 'supports_model_requirements', False):
                raise AgentError('model_unsupported', f'{agent.name} does not choose models by need.')
        delegation_id = f'delegation-{uuid4().hex[:12]}'
        title = (title or instruction).strip()[:80]
        self._transcripts[delegation_id] = deque(maxlen=self._limit)
        record = Delegation(delegation_id, agent.id, title, '', 'queued', parent_task=parent_task,
                            conversation=conversation, cwd=cwd, started_at=_now(), model=model, needs=needs,
                            approval_required=bool(self._requires_approval and self._requires_approval(agent, model)))
        self._delegations[delegation_id] = record
        try:
            return self._run(record, instruction, owner=owner)
        except BaseException:
            self._delegations.pop(delegation_id, None)
            self._transcripts.pop(delegation_id, None)
            raise

    def send(self, delegation_id: str, message: str) -> Delegation:
        """Give a delegation more to do: steer the current run, or continue its session in a new run."""
        record = self.delegation(delegation_id)
        if not isinstance(message, str) or not message.strip():
            raise AgentError('invalid_instruction', 'A message needs content.')
        if record.running:
            try:
                self.tasks.send(record.task_id, message)
                return record
            except TaskError as error:
                if error.code != 'task_finished':
                    raise
        return self._run(record, message, owner=None)

    async def stop(self, delegation_id: str) -> Delegation:
        record = self.delegation(delegation_id)
        if record.running:
            await self.tasks.stop(record.task_id, reason='stopped')
        return self.delegation(delegation_id)

    def delegation(self, delegation_id: str) -> Delegation:
        record = self._delegations.get(delegation_id)
        if record is None:
            raise AgentError('unknown_delegation', f'Unknown delegation {delegation_id}.')
        return record

    def delegations(self, *, conversation: str | None = None, running: bool | None = None) -> tuple[Delegation, ...]:
        return tuple(record for record in self._delegations.values()
                     if (conversation is None or record.conversation == conversation)
                     and (running is None or record.running == running))

    def transcript(self, delegation_id: str, *, last: int | None = None) -> tuple[TranscriptEntry, ...]:
        self.delegation(delegation_id)
        entries = tuple(self._transcripts[delegation_id])
        return entries[-last:] if last else entries

    async def close(self) -> None:
        for record in self.delegations(running=True):
            try:
                await self.tasks.stop(record.task_id, reason='closed')
            except TaskError:
                pass
        self._unsubscribe()

    # Internals

    def _run(self, record: Delegation, instruction: str, *, owner: str | None) -> Delegation:
        agent = self.agent(record.agent)
        parent = record.parent_task
        if parent is not None:
            try:
                if self.tasks.info(parent).finished:
                    parent = None
            except TaskError:
                parent = None

        async def work(control: TaskControl) -> str:
            text = instruction
            result = ''
            while True:
                if record.approval_required:
                    approval_id = uuid4().hex
                    control.update(approval_id=approval_id)
                    if not await control.pause('agent_spending_approval', {
                            'agent': agent.id, 'model': record.model, 'approval_id': approval_id}):
                        raise AgentError('approval_declined', 'External agent use was not approved.')
                result = await self._turn(agent, record.id, text, control)
                pending = control.pending()
                if not pending:
                    self._delegations[record.id] = replace(self._delegations[record.id], result=result)
                    return result
                text = '\n\n'.join(str(item) for item in pending)

        info = self.tasks.start('agent', record.title, work, parent_id=parent, lane=record.id, owner=owner,
                                metadata={'agent': agent.id, 'delegation': record.id, 'model': record.model,
                                          'approval_required': record.approval_required}, inherit_trace=False)
        self._by_task[info.id] = record.id
        updated = replace(record, task_id=info.id, status=info.status, result=None, error=None)
        self._delegations[record.id] = updated
        return updated

    async def _turn(self, agent: Agent, delegation_id: str, instruction: str, control: TaskControl) -> str:
        record = self._delegations[delegation_id]
        self._append(delegation_id, 'instruction', instruction)
        final, failure, last = None, None, None
        with span('agent.run', logger=log, task_id=control.id, agent=agent.id) as step:
            extra = {'needs': record.needs} if record.needs is not None else {}
            async for output in agent.run(instruction, session=record.session, cwd=record.cwd, model=record.model,
                                          **extra):
                if output.kind == 'session':
                    self._delegations[delegation_id] = replace(self._delegations[delegation_id], session=output.text)
                elif output.kind == 'text' and output.text:
                    last = output.text
                    self._append(delegation_id, 'text', output.text)
                    control.report('agent_text', delegation=delegation_id)
                elif output.kind == 'tool':
                    self._append(delegation_id, 'tool', _summary(output), tool=output.text)
                    control.update(status_line=f'using {output.text}'[:80])
                elif output.kind == 'result':
                    final = output.text or last
                    if output.text and output.text != last:
                        self._append(delegation_id, 'result', output.text)
                elif output.kind == 'error':
                    failure = output.text
                    self._append(delegation_id, 'error', output.text)
            if failure and not final:
                step.fail('agent_failed')
                raise AgentError('agent_failed', failure[:MAX_MIRRORED])
        return (final or last or '')[:MAX_MIRRORED]

    def _append(self, delegation_id: str, role: str, text: str, **data: Any) -> None:
        self._transcripts[delegation_id].append(TranscriptEntry(role, text[:MAX_MIRRORED], _now(), data))

    def _task_event(self, event: TaskEvent) -> None:
        delegation_id = self._by_task.get(event.task_id)
        if delegation_id is None or event.kind not in ('started', 'paused', 'resumed', 'finished'):
            return
        record = self._delegations.get(delegation_id)
        if record is None or record.task_id != event.task_id:
            return
        info = self.tasks.info(event.task_id)
        changes: dict[str, Any] = {'status': info.status}
        if event.kind == 'finished':
            self._by_task.pop(event.task_id, None)
            if info.status != 'completed':
                changes['error'] = self._failure(record.id) or info.error
        record = replace(record, **changes)
        self._delegations[delegation_id] = record
        if event.kind == 'finished':
            for listener in tuple(self._listeners):
                try:
                    listener(record)
                except Exception:
                    log.exception('Delegation listener failed', extra={'event': 'agent.listener_failed'})

    def _failure(self, delegation_id: str) -> str | None:
        for entry in reversed(self._transcripts[delegation_id]):
            if entry.role == 'error':
                return entry.text
            if entry.role == 'instruction':
                break
        return None


def describe(record: Delegation) -> dict[str, Any]:
    return {'id': record.id, 'agent': record.agent, 'title': record.title, 'status': record.status,
            'task_id': record.task_id, 'result': record.result, 'error': record.error,
            'model': record.model, 'approval_required': record.approval_required,
            'needs': ({'task_area': record.needs.task_area, 'minimum_strength': record.needs.minimum_strength}
                      if record.needs is not None else None)}


def describe_all(records: Sequence[Delegation]) -> list[dict[str, Any]]:
    return [describe(record) for record in records]

