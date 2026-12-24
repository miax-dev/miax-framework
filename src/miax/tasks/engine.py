"""The Task Engine: every unit of current work, with one place to list, steer and stop it.

A task is any piece of work a host runs: a reply in a conversation, a delegated
agent, a background job. The engine does not know what the work does. It runs
the work's coroutine, tracks its status and parentage, delivers messages to it,
holds it while it waits for a decision, and stops it.

Tasks that share a ``lane`` run one at a time, in the order they were started;
tasks in different lanes run concurrently.
"""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
import logging
from typing import Any, Literal
from uuid import uuid4

from miax.identity import Identity
from miax.observe import TraceContext, current, guard_task, span, use

log = logging.getLogger(__name__)

TASK_ENGINE = 'miax.tasks/1'
TASK_EVENT = 'miax.tasks.task/1'

type TaskStatus = Literal['queued', 'running', 'paused', 'completed', 'failed', 'stopped']
FINISHED: frozenset[str] = frozenset({'completed', 'failed', 'stopped'})
# Lifecycle notices published to the Event Engine. Progress stays in-process because it may carry content.
NOTICES = frozenset({'queued', 'started', 'paused', 'resumed', 'finished'})


class TaskError(Exception):
    """A refused or unsuccessful task operation.

    Codes: ``unknown_task``, ``task_finished``, ``invalid_task``, ``invalid_schedule``,
    ``closed``, ``stopped``, ``failed``.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class TaskInfo:
    id: str
    kind: str
    title: str
    status: TaskStatus
    parent_id: str | None = None
    children: tuple[str, ...] = ()
    lane: str | None = None
    owner: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    paused_for: str | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @property
    def finished(self) -> bool:
        return self.status in FINISHED


@dataclass(frozen=True)
class TaskEvent:
    """``kind``: queued, started, paused, resumed, message, finished, or a kind the work reports."""

    task_id: str
    kind: str
    data: Mapping[str, Any] = field(default_factory=dict)
    at: datetime = field(default_factory=_now)


@dataclass(frozen=True)
class TaskNode:
    info: TaskInfo
    children: tuple['TaskNode', ...] = ()


@dataclass(frozen=True)
class Schedule:
    id: str
    kind: str
    title: str
    next_at: datetime
    every: float | None = None
    lane: str | None = None
    owner: str | None = None


type Work = Callable[['TaskControl'], Awaitable[Any]]
type TaskListener = Callable[[TaskEvent], None]


class TaskControl:
    """What running work uses to talk to the engine about itself."""

    def __init__(self, engine: 'TaskEngine', task_id: str):
        self.engine, self.id = engine, task_id
        self._inbox: asyncio.Queue[Any] = asyncio.Queue()
        self._decision: asyncio.Future[bool] | None = None

    @property
    def info(self) -> TaskInfo:
        return self.engine.info(self.id)

    async def receive(self) -> Any:
        """Wait for the next message sent to this task."""
        return await self._inbox.get()

    def pending(self) -> list[Any]:
        """Messages sent while the work was busy, without waiting."""
        items = []
        while not self._inbox.empty():
            items.append(self._inbox.get_nowait())
        return items

    def report(self, kind: str = 'progress', **data: Any) -> None:
        """Tell in-process listeners about progress. Reports are never published as notices."""
        if kind in NOTICES or kind == 'message':
            raise TaskError('invalid_task', f'{kind} is reserved for the engine.')
        self.engine._emit(TaskEvent(self.id, kind, data))

    def update(self, **metadata: Any) -> None:
        """Merge metadata that describes the task, such as a short status for the user."""
        task = self.engine._task(self.id)
        task.info = replace(task.info, metadata={**task.info.metadata, **metadata})

    async def pause(self, reason: str, details: Mapping[str, Any] | None = None) -> bool:
        """Wait for ``TaskEngine.resume``. Returns whether to proceed; stopping the task answers ``False``."""
        self._decision = asyncio.get_running_loop().create_future()
        self.engine._set(self.id, 'paused', paused_for=reason)
        self.engine._emit(TaskEvent(self.id, 'paused', {'reason': reason, **dict(details or {})}))
        try:
            return await self._decision
        finally:
            self._decision = None
            if self.engine._task(self.id).info.status == 'paused':
                self.engine._set(self.id, 'running', paused_for=None)
                self.engine._emit(TaskEvent(self.id, 'resumed', {}))


@dataclass
class _Task:
    info: TaskInfo
    control: TaskControl
    work: Work
    trace: TraceContext | None
    inherit_trace: bool
    done: asyncio.Event = field(default_factory=asyncio.Event)
    released: asyncio.Event = field(default_factory=asyncio.Event)
    runner: asyncio.Task | None = None
    result: Any = None
    failure: BaseException | None = None


class TaskEngine:
    def __init__(self, *, events=None, history: int = 200):
        if type(history) is not int or history < 0:
            raise ValueError('history must be a non-negative integer.')
        self._origin = Identity('miax.tasks')
        self.events = None
        self._tasks: dict[str, _Task] = {}
        self._finished: deque[str] = deque()
        self._history = history
        self._lanes: dict[str, asyncio.Event] = {}
        self._listeners: list[TaskListener] = []
        self._schedules: dict[str, tuple[Schedule, asyncio.Task]] = {}
        self._open = True
        if events is not None:
            self.attach_events(events)

    def attach_events(self, events) -> None:
        """Publish lifecycle notices, without content, to an Event Engine."""
        events.register_type(TASK_EVENT, registrar=self._origin)
        self.events = events

    def detach_events(self) -> None:
        self.events = None

    # Observation

    def subscribe(self, listener: TaskListener) -> Callable[[], None]:
        """Receive every task event in-process, including reports that may carry content."""
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def info(self, task_id: str) -> TaskInfo:
        return self._task(task_id).info

    def tasks(self, *, include_finished: bool = False, kind: str | None = None, owner: str | None = None,
              parent_id: str | None = None, lane: str | None = None) -> tuple[TaskInfo, ...]:
        return tuple(task.info for task in self._tasks.values()
                     if (include_finished or not task.info.finished)
                     and (kind is None or task.info.kind == kind)
                     and (owner is None or task.info.owner == owner)
                     and (parent_id is None or task.info.parent_id == parent_id)
                     and (lane is None or task.info.lane == lane))

    def tree(self, root: str | None = None, *, include_finished: bool = False) -> tuple[TaskNode, ...]:
        def node(info: TaskInfo) -> TaskNode:
            children = [self._tasks[child].info for child in info.children if child in self._tasks]
            return TaskNode(info, tuple(node(child) for child in children if include_finished or not child.finished))
        if root is not None:
            return (node(self.info(root)),)
        return tuple(node(task.info) for task in self._tasks.values()
                     if (task.info.parent_id is None or task.info.parent_id not in self._tasks
                         or (not include_finished and self._tasks[task.info.parent_id].info.finished))
                     and (include_finished or not task.info.finished))

    # Lifecycle

    def start(self, kind: str, title: str, work: Work, *, parent_id: str | None = None, lane: str | None = None,
              owner: str | None = None, metadata: Mapping[str, Any] | None = None, id: str | None = None,
              inherit_trace: bool = True) -> TaskInfo:
        """Queue work and return at once.

        ``inherit_trace`` continues the caller's trace; otherwise the task runs in
        its own trace, linked to the caller's.
        """
        if not self._open:
            raise TaskError('closed', 'The Task Engine is closed.')
        for name, value in (('kind', kind), ('title', title)):
            if not isinstance(value, str) or not value.strip():
                raise TaskError('invalid_task', f'A task needs a non-empty {name}.')
        if not callable(work):
            raise TaskError('invalid_task', 'A task needs work to run.')
        task_id = id or f'{kind.split(".")[-1][:24]}-{uuid4().hex[:12]}'
        existing = self._tasks.get(task_id)
        if existing is not None and not existing.info.finished:
            raise TaskError('invalid_task', f'Task {task_id} is already running.')
        parent = self._task(parent_id) if parent_id is not None else None
        if parent is not None and parent.info.finished:
            raise TaskError('task_finished', f'Task {parent_id} has finished.')
        if existing is not None:
            self._tasks.pop(task_id)
        info = TaskInfo(task_id, kind, title.strip()[:200], 'queued', parent_id, (), lane, owner,
                        dict(metadata or {}))
        task = _Task(info, TaskControl(self, task_id), work, current(), inherit_trace)
        self._tasks[task_id] = task
        if parent is not None:
            parent.info = replace(parent.info, children=(*parent.info.children, task_id))
        previous = self._lanes.get(lane) if lane is not None else None
        if lane is not None:
            self._lanes[lane] = task.released
        self._emit(TaskEvent(task_id, 'queued', {}))
        with use(None):
            task.runner = guard_task(asyncio.create_task(self._run(task, previous), name=f'miax-task:{task_id}'),
                                     logger=log)
        return task.info

    async def wait(self, task_id: str) -> Any:
        """The task's result. Raises ``TaskError`` (``stopped`` or ``failed``) when it did not complete."""
        task = self._task(task_id)
        await task.done.wait()
        if task.info.status == 'completed':
            return task.result
        if task.info.status == 'stopped':
            raise TaskError('stopped', f'Task {task_id} was stopped.')
        raise TaskError('failed', f'Task {task_id} failed: {task.info.error}') from task.failure

    def send(self, task_id: str, message: Any) -> None:
        """Deliver a message to the running work, for it to take into account."""
        task = self._task(task_id)
        if task.info.finished:
            raise TaskError('task_finished', f'Task {task_id} has finished.')
        task.control._inbox.put_nowait(message)
        self._emit(TaskEvent(task_id, 'message', {}))

    def resume(self, task_id: str, proceed: bool = True) -> bool:
        """Answer a paused task. Returns whether it was waiting."""
        decision = self._task(task_id).control._decision
        if decision is None or decision.done():
            return False
        decision.set_result(bool(proceed))
        return True

    async def stop(self, task_id: str, *, subtree: bool = True, reason: str = 'stopped') -> None:
        task = self._task(task_id)
        if subtree:
            for child in task.info.children:
                if child in self._tasks:
                    await self.stop(child, reason=reason)
        if task.info.finished:
            return
        running = task.info.status in ('running', 'paused')
        decision = task.control._decision
        self._finish(task, 'stopped', error=reason)
        if decision is not None and not decision.done():
            decision.set_result(False)
            await asyncio.sleep(0)
        if not running:
            # Queued work keeps its place until the work before it ends, then sees it was stopped.
            task.done.set()
            return
        runner = task.runner
        if runner is not None and runner is not asyncio.current_task() and not runner.done():
            runner.cancel()
            try:
                await runner
            except (asyncio.CancelledError, Exception):
                pass
            task.done.set()

    async def close(self) -> None:
        """Stop accepting work, cancel schedules and stop every task."""
        self._open = False
        for _, runner in self._schedules.values():
            runner.cancel()
        self._schedules.clear()
        for task in list(self._tasks.values()):
            if not task.info.finished:
                await self.stop(task.info.id, reason='closed')

    def open(self) -> None:
        """Accept work again after ``close``."""
        self._open = True

    # Scheduling

    def schedule(self, kind: str, title: str, work: Callable[[], Work], *, delay: float = 0,
                 every: float | None = None, lane: str | None = None, owner: str | None = None,
                 metadata: Mapping[str, Any] | None = None) -> Schedule:
        """Start a task after ``delay`` seconds and, with ``every``, repeatedly. ``work`` builds each run's work."""
        if not self._open:
            raise TaskError('closed', 'The Task Engine is closed.')
        if (isinstance(delay, bool) or not isinstance(delay, (int, float)) or delay < 0
                or (every is not None and (isinstance(every, bool) or not isinstance(every, (int, float))
                                           or every <= 0))):
            raise TaskError('invalid_schedule', 'Delays must be non-negative and intervals positive.')
        item = Schedule(uuid4().hex, kind, title, _now() + timedelta(seconds=delay), every, lane, owner)

        async def run():
            wait = delay
            try:
                while True:
                    await asyncio.sleep(wait)
                    if not self._open:
                        break
                    self.start(kind, title, work(), lane=lane, owner=owner,
                               metadata={**dict(metadata or {}), 'schedule_id': item.id}, inherit_trace=False)
                    if every is None:
                        break
                    wait = every
                    if item.id in self._schedules:
                        self._schedules[item.id] = (replace(item, next_at=_now() + timedelta(seconds=every)),
                                                    self._schedules[item.id][1])
            finally:
                self._schedules.pop(item.id, None)

        with use(None):
            runner = guard_task(asyncio.create_task(run(), name=f'miax-schedule:{item.id}'), logger=log)
        self._schedules[item.id] = (item, runner)
        return item

    def cancel_schedule(self, schedule_id: str) -> bool:
        entry = self._schedules.pop(schedule_id, None)
        if entry:
            entry[1].cancel()
        return entry is not None

    def schedules(self, *, owner: str | None = None) -> tuple[Schedule, ...]:
        return tuple(item for item, _ in self._schedules.values() if owner is None or item.owner == owner)

    # Internals

    def _task(self, task_id: str | None) -> _Task:
        task = self._tasks.get(task_id) if task_id is not None else None
        if task is None:
            raise TaskError('unknown_task', f'Unknown task {task_id}.')
        return task

    async def _run(self, task: _Task, previous: asyncio.Event | None) -> None:
        try:
            if previous is not None:
                await previous.wait()
            if task.info.finished:
                return
            self._set(task.info.id, 'running', started_at=_now())
            self._emit(TaskEvent(task.info.id, 'started', {}))
            trace = {'parent': task.trace} if task.inherit_trace else {'parent': None, 'link': task.trace}
            with span('task.run', logger=log, task_id=task.info.id, kind=task.info.kind, **trace) as step:
                try:
                    result = await task.work(task.control)
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    code = getattr(error, 'code', None)
                    code = code if isinstance(code, str) else type(error).__name__
                    step.fail(code, error)
                    task.failure = error
                    if not task.info.finished:
                        self._finish(task, 'failed', error=code)
                else:
                    task.result = result
                    if not task.info.finished:
                        self._finish(task, 'completed')
                step.set(status=task.info.status)
        except asyncio.CancelledError:
            if not task.info.finished:
                self._finish(task, 'stopped', error='cancelled')
            raise
        finally:
            task.done.set()
            task.released.set()
            lane = task.info.lane
            if lane is not None and self._lanes.get(lane) is task.released:
                del self._lanes[lane]

    def _set(self, task_id: str, status: TaskStatus, **changes: Any) -> None:
        task = self._task(task_id)
        task.info = replace(task.info, status=status, **changes)

    def _finish(self, task: _Task, status: TaskStatus, *, error: str | None = None) -> None:
        self._set(task.info.id, status, error=error, paused_for=None, finished_at=_now())
        self._emit(TaskEvent(task.info.id, 'finished', {'status': status, **({'error': error} if error else {})}))
        self._finished.append(task.info.id)
        for _ in range(max(len(self._finished) - self._history, 0)):
            finished_id = self._finished.popleft()
            if not self._forget(finished_id):
                self._finished.append(finished_id)

    def _forget(self, task_id: str) -> bool:
        """Drop a finished task whose runner and children are done. Returns whether it is gone."""
        task = self._tasks.get(task_id)
        if task is None:
            return True
        if not task.info.finished or not task.released.is_set() or any(
                child in self._tasks and not self._tasks[child].info.finished for child in task.info.children):
            return False
        del self._tasks[task_id]
        return True

    def _emit(self, event: TaskEvent) -> None:
        for listener in tuple(self._listeners):
            try:
                listener(event)
            except Exception:
                log.exception('Task listener failed', extra={'event': 'task.listener_failed'})
        if self.events is None or event.kind not in NOTICES:
            return
        task = self._tasks.get(event.task_id)
        if task is None:
            return
        info = task.info
        payload = {'task_id': info.id, 'kind': event.kind, 'task_kind': info.kind, 'status': info.status,
                   'parent_id': info.parent_id, 'lane': info.lane, 'owner': info.owner}
        if event.kind == 'finished' and info.error is not None:
            payload['error'] = info.error
        try:
            from miax.event import Event
            self.events.publish(Event(TASK_EVENT, payload, self._origin))
        except Exception:
            log.exception('Publishing a task notice failed', extra={'event': 'task.notice_failed'})
