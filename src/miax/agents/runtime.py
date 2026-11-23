"""The agent runtime: start, supervise, connect and stop agents."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import hashlib
import logging
import re
from typing import Any

from miax.context import ContextError, ContextService, context_tools
from miax.context.records import new_id, now
from miax.event import Event
from miax.identity import Identity
from miax.neural import NeuralEngine
from miax.neural.text.messages import ToolCall, ToolSpec
from miax.tools import ScopedTools, ToolInput, ToolInvocationContext
from miax.tools.engine import ToolEngine, ToolResult

from .agent import Agent, AgentEvent, AgentInfo, Inbound
from .external import ExternalAgent, ExternalAgentAdapter
from .board import InMemoryWorkBoard, WorkBoard, WorkItem, create_item, update_item
from .profiles import AdvisoryLimits, AgentError, AgentProfile, ProfileRegistry

log = logging.getLogger(__name__)

AGENT_RUNTIME = 'miax.agents/1'
AGENT_EVENT = 'miax.agents.event/1'
SPAWNING_TOOLS = frozenset({'start_agent', 'start_external_agent', 'stop_agent', 'resume_agent', 'replace_agent'})

type AgentListener = Callable[[AgentEvent], None]


@dataclass(frozen=True)
class AgentNode:
    info: AgentInfo
    children: tuple['AgentNode', ...]


@dataclass(frozen=True)
class Schedule:
    id: str
    agent_id: str
    content: str
    next_at: datetime
    every: float | None = None


def _min(first: int | None, second: int | None) -> int | None:
    return second if first is None else first if second is None else min(first, second)


class AgentRuntime:
    """Supervises agents. Limits are advisory: reaching one pauses the agent and asks its supervisor."""

    def __init__(self, neural: NeuralEngine, contexts: ContextService, profiles: ProfileRegistry | None = None, *,
                 tools: ToolEngine | None = None, board: WorkBoard | None = None, events=None,
                 scoped: Sequence[ScopedTools] = (), adapters: Sequence['ExternalAgentAdapter'] = ()):
        self.neural, self.contexts = neural, contexts
        self.profiles = profiles or ProfileRegistry()
        self.tools, self.board, self.events = tools, board or InMemoryWorkBoard(), events
        self._origin = Identity('miax.agents')
        self._agents: dict[str, Agent] = {}
        self._listeners: list[AgentListener] = []
        self._schedules: dict[str, tuple[Schedule, asyncio.Task]] = {}
        self.adapters: dict[str, ExternalAgentAdapter] = {adapter.id: adapter for adapter in adapters}
        from .tools import runtime_tools
        self._scoped = (context_tools(contexts), runtime_tools(self), *scoped)
        self._registered_tools: ToolEngine | None = None

    async def open(self) -> None:
        await self.board.open()
        registered: list[ScopedTools] = []
        try:
            if self.events is not None:
                self.events.register_type(AGENT_EVENT, registrar=self._origin)
            if self.tools is not None:
                for provider in self._scoped:
                    registered.append(provider)
                    refusals = self.tools.add_provider(provider)
                    if refusals:
                        detail = '; '.join(f'{item.name}: {item.message}' for item in refusals)
                        raise AgentError('invalid_tools', f'Tool provider {provider.id} was refused: {detail}')
                self._registered_tools = self.tools
        except BaseException:
            if self.tools is not None:
                for provider in reversed(registered):
                    self.tools.remove_provider(provider)
            await self.board.close()
            raise

    async def close(self) -> None:
        for _, task in self._schedules.values():
            task.cancel()
        self._schedules.clear()
        try:
            for agent in [agent for agent in self._agents.values() if agent.parent_id is None]:
                await self.stop(agent.id)
        finally:
            if self._registered_tools is not None:
                for provider in self._scoped:
                    self._registered_tools.remove_provider(provider)
                self._registered_tools = None
            await self.board.close()

    # Observation

    def subscribe(self, listener: AgentListener) -> Callable[[], None]:
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def _emit(self, event: AgentEvent) -> None:
        for listener in tuple(self._listeners):
            try:
                listener(event)
            except Exception:
                log.exception('Agent listener failed')
        if self.events is not None and event.kind != 'delta':
            try:
                self.events.publish(Event(AGENT_EVENT, {'agent_id': event.agent_id, 'kind': event.kind,
                                                        **event.data,
                                                        **({'request_id': event.request_id}
                                                           if event.request_id is not None else {})}, self._origin))
            except Exception:
                log.exception('Publishing agent event failed')

    def agent(self, agent_id: str) -> Agent:
        if agent_id not in self._agents:
            raise AgentError('unknown_agent', f'Unknown agent {agent_id}.')
        return self._agents[agent_id]

    def agents(self, *, include_stopped: bool = False) -> tuple[AgentInfo, ...]:
        return tuple(agent.info for agent in self._agents.values() if include_stopped or agent.alive)

    def tree(self, root: str | None = None, *, include_stopped: bool = False) -> tuple[AgentNode, ...]:
        def node(agent: Agent) -> AgentNode:
            return AgentNode(agent.info, tuple(node(self._agents[child]) for child in agent.children
                                               if include_stopped or self._agents[child].alive))
        roots = [self.agent(root)] if root else [agent for agent in self._agents.values() if agent.parent_id is None]
        return tuple(node(agent) for agent in roots if include_stopped or agent.alive)

    # Lifecycle

    def connection(self, connection_id: str):
        if connection_id not in self.neural.connections:
            raise AgentError('unknown_connection', f'Unknown model connection {connection_id}.')
        return self.neural.connections[connection_id]

    async def start(self, profile: str | AgentProfile, *, task: str | None = None, parent_id: str | None = None,
                    context_id: str | None = None, title: str | None = None, sender: str = 'user',
                    id: str | None = None) -> Agent:
        profile = self.profiles.get(profile) if isinstance(profile, str) else profile
        parent = self.agent(parent_id) if parent_id else None
        if parent and not parent.alive:
            raise AgentError('agent_stopped', f'Agent {parent_id} is stopped.')
        limits = profile.limits
        hold = None
        if parent:
            inherited = None if parent.limits.max_depth is None else parent.limits.max_depth - 1
            limits = replace(limits, max_depth=_min(limits.max_depth, max(inherited, 0) if inherited is not None
                                                    else None))
            live = sum(1 for child in parent.children if self._agents[child].alive)
            if parent.limits.max_depth is not None and parent.limits.max_depth < 1:
                hold = ('max_depth', {'depth': parent.depth + 1})
            elif parent.limits.max_children is not None and live >= parent.limits.max_children:
                hold = ('max_children', {'children': live + 1})
        agent_id = id or f'{profile.id.split(":")[-1][:24]}-{new_id()[:8]}'
        if agent_id in self._agents and self._agents[agent_id].alive:
            raise AgentError('agent_exists', f'Agent {agent_id} is already running.')
        if context_id:
            await self.contexts.context(context_id)
        else:
            context_id = (await self.contexts.create_context(
                profile.context.kind, title or (task or profile.name)[:80],
                parent_id=parent.context_id if parent else None,
                metadata={'profile': profile.id, 'agent_id': agent_id})).id
        writer = await self.contexts.writer(context_id)
        if writer and writer in self._agents and self._agents[writer].alive:
            raise AgentError('writer_conflict', f'Context {context_id} is being written by {writer}.')
        if writer and writer != agent_id:
            await self.contexts.hand_over(context_id, agent_id)
        else:
            await self.contexts.attach(context_id, agent_id)
        agent = Agent(self, agent_id, profile, context_id, parent_id=parent_id,
                      depth=parent.depth + 1 if parent else 0, limits=limits,
                      origin_request_id=parent._request_id if parent else None)
        self._agents[agent_id] = agent
        if parent:
            parent.children.append(agent_id)
        self._emit(AgentEvent(agent_id, 'started', {'profile': profile.id, 'parent_id': parent_id,
                                                    'context_id': context_id}))
        agent.start(hold=hold)
        if task:
            agent.send(Inbound(task, sender=parent_id or sender))
        return agent

    async def start_external(self, adapter: str | ExternalAgentAdapter, task: str, *, parent_id: str | None = None,
                             title: str | None = None, cwd: str | None = None) -> ExternalAgent:
        """Run an external agent as a child, mirrored into its own context and a work item."""
        if isinstance(adapter, str):
            if adapter not in self.adapters:
                raise AgentError('unknown_adapter', f'Unknown external agent {adapter}.')
            adapter = self.adapters[adapter]
        parent = self.agent(parent_id) if parent_id else None
        agent_id = f'{adapter.id}-{new_id()[:8]}'
        title = title or task[:80]
        context = await self.contexts.create_context('external', title, parent_id=parent.context_id if parent else None,
                                                     metadata={'adapter': adapter.id, 'agent_id': agent_id})
        await self.contexts.attach(context.id, agent_id)
        item = await self.create_work(title, created_by=parent_id, owner=agent_id, description=task,
                                      context_id=context.id)
        agent = ExternalAgent(self, agent_id, adapter, context.id, parent_id=parent_id,
                              depth=parent.depth + 1 if parent else 0, work_item_id=item.id, cwd=cwd,
                              origin_request_id=parent._request_id if parent else None)
        self._agents[agent_id] = agent
        if parent:
            parent.children.append(agent_id)
        self._emit(AgentEvent(agent_id, 'started', {'adapter': adapter.id, 'parent_id': parent_id,
                                                    'context_id': context.id, 'item_id': item.id}))
        agent.start()
        agent.send(Inbound(task, sender=parent_id or 'user'))
        return agent

    def send(self, agent_id: str, content: str, *, sender: str = 'user', role: str = 'user',
             data: Mapping[str, Any] | None = None, recorded: bool = False, guidance: str | None = None,
             request_id: str | None = None) -> None:
        agent = self.agent(agent_id)
        if not agent.alive:
            raise AgentError('agent_stopped', f'Agent {agent_id} is stopped.')
        agent.send(Inbound(content, sender, role, dict(data or {}), recorded, guidance, request_id))

    def resume(self, agent_id: str, proceed: bool = True) -> bool:
        """Answer a paused agent's limit notice."""
        return self.agent(agent_id).decide(proceed)

    async def stop(self, agent_id: str, *, subtree: bool = True, reason: str = 'stopped') -> None:
        agent = self.agent(agent_id)
        if subtree:
            for child in tuple(agent.children):
                await self.stop(child, reason=reason)
        if not agent.alive:
            return
        for schedule_id in [key for key, (item, _) in self._schedules.items() if item.agent_id == agent_id]:
            self.cancel_schedule(schedule_id)
        await agent.stop()
        try:
            await self.contexts.detach(agent.context_id, agent_id)
        except ContextError:
            pass
        self._emit(AgentEvent(agent_id, 'stopped', {'reason': reason}))

    async def replace(self, agent_id: str, profile: str | AgentProfile) -> Agent:
        """Continue an agent's work with another profile on the same context, keeping its children."""
        old = self.agent(agent_id)
        profile = self.profiles.get(profile) if isinstance(profile, str) else profile
        await old.stop()
        new = Agent(self, f'{profile.id.split(":")[-1][:24]}-{new_id()[:8]}', profile, old.context_id,
                    parent_id=old.parent_id, depth=old.depth, limits=profile.limits,
                    origin_request_id=old.origin_request_id)
        await self.contexts.hand_over(old.context_id, new.id)
        new.children = old.children
        old.children = []
        for child in new.children:
            self._agents[child].parent_id = new.id
        if old.parent_id:
            siblings = self._agents[old.parent_id].children
            siblings[siblings.index(old.id)] = new.id
        self._agents[new.id] = new
        self._emit(AgentEvent(old.id, 'replaced', {'by': new.id, 'profile': profile.id}))
        self._emit(AgentEvent(new.id, 'started', {'profile': profile.id, 'parent_id': new.parent_id,
                                                  'context_id': new.context_id, 'replaces': old.id}))
        new.start()
        return new

    # Callbacks from agents

    def _supervisor(self, agent: Agent) -> Agent | None:
        parent = self._agents.get(agent.parent_id) if agent.parent_id else None
        return parent if parent and parent.alive else None

    def _limit_reached(self, agent: Agent, kind: str, details: Mapping[str, Any]) -> None:
        self._emit(AgentEvent(agent.id, 'limit', {'limit': kind, **details}, request_id=agent._request_id))
        if supervisor := self._supervisor(agent):
            supervisor.send(Inbound(
                f'Agent {agent.id} ({agent.profile.name}) reached its advisory {kind} limit {dict(details)} and '
                'is paused. Use resume_agent to let it continue or stop_agent to stop it.',
                sender=agent.id, role='event', data={'kind': 'limit', 'agent_id': agent.id, 'limit': kind}))

    def _turn_finished(self, agent: Agent, final: str | None, batch: Sequence[Inbound]) -> None:
        if final and (supervisor := self._supervisor(agent)):
            supervisor.send(Inbound(f'{agent.profile.name} ({agent.id}) reports:\n{final}', sender=agent.id,
                                    role='event', data={'kind': 'report', 'agent_id': agent.id},
                                    request_id=agent.origin_request_id))

    def _turn_failed(self, agent: Agent, error: Exception) -> None:
        if supervisor := self._supervisor(agent):
            supervisor.send(Inbound(f'{agent.profile.name} ({agent.id}) failed: {error}', sender=agent.id,
                                    role='event', data={'kind': 'failure', 'agent_id': agent.id},
                                    request_id=agent.origin_request_id))

    # Tools

    def _offered(self, agent: Agent) -> tuple[dict[str, Any], dict[str, tuple[str, str]]]:
        engine: dict[str, tuple[str, str]] = {}
        definitions: dict[str, Any] = {}
        if self.tools is not None:
            specs = [spec for spec in self.tools.specs()
                     if agent.profile.allows(spec.name, spec.provider_id)
                     and (agent.profile.can_spawn or spec.name not in SPAWNING_TOOLS)]
            counts: dict[str, int] = {}
            for spec in specs:
                counts[spec.name] = counts.get(spec.name, 0) + 1
            for spec in specs:
                exposed = spec.name if counts[spec.name] == 1 else f'{spec.provider_id}__{spec.name}'
                if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', exposed):
                    digest = hashlib.sha256(f'{spec.provider_id}:{spec.name}'.encode()).hexdigest()[:12]
                    exposed = f'{spec.name[:50]}__{digest}'
                if exposed in definitions:
                    raise AgentError('tool_name_conflict', f'Tool name {exposed} is offered more than once.')
                engine[exposed] = (spec.name, spec.provider_id)
                definitions[exposed] = spec
        return definitions, engine

    def tool_specs(self, agent: Agent) -> list[ToolSpec]:
        definitions, _ = self._offered(agent)
        return [ToolSpec(name, definition.description, definition.parameters)
                for name, definition in definitions.items()]

    async def call_tool(self, agent: Agent, call: ToolCall, *, inputs: Sequence[Inbound] = ()) -> ToolResult:
        definitions, engine = self._offered(agent)
        if call.name not in definitions:
            return ToolResult(f'Tool {call.name} is not available to this agent.', True, 'unknown_tool')
        name, provider = engine[call.name]

        def source(item: Inbound) -> ToolInput:
            origin = item.data.get('origin')
            origin = origin if isinstance(origin, Mapping) else {}
            def label(key: str) -> str | None:
                value = origin.get(key)
                return value.strip()[:80] if isinstance(value, str) and value.strip() else None
            return ToolInput(item.role, item.sender, item.content, item.request_id,
                             interface=label('interface'), device=label('device'))

        context = ToolInvocationContext(
            agent_id=agent.id, context_id=agent.context_id, request_id=agent._request_id,
            origin_request_id=agent.origin_request_id, inputs=tuple(source(item) for item in inputs),
            scope={'agent': agent, 'runtime': self, 'agent_turn': asyncio.current_task() is agent._task})
        return await self.tools.invoke(name, call.arguments, provider=provider, context=context)

    # Work board

    async def create_work(self, title: str, *, created_by: str | None = None, **details) -> WorkItem:
        item = await create_item(self.board, title, created_by=created_by, **details)
        self._emit(AgentEvent(created_by or 'system', 'work', {'item_id': item.id, 'status': item.status,
                                                               'title': item.title}))
        return item

    async def update_work(self, item_id: str, *, by: str | None = None, notify: bool = True, **changes) -> WorkItem:
        item = await update_item(self.board, item_id, **changes)
        self._emit(AgentEvent(by or 'system', 'work', {'item_id': item.id, 'status': item.status,
                                                       'title': item.title}))
        creator = self._agents.get(item.created_by) if item.created_by else None
        if notify and creator and creator.alive and item.created_by != by and 'status' in changes:
            creator.send(Inbound(f'Work item "{item.title}" ({item.id}) is now {item.status}'
                                 + (f': {item.result}' if item.result else '.'), sender=by or 'system',
                                 role='event', data={'kind': 'work', 'item_id': item.id}))
        return item

    # Scheduling

    def schedule(self, agent_id: str, content: str, *, delay: float = 0, every: float | None = None) -> Schedule:
        self.agent(agent_id)
        if delay < 0 or (every is not None and every <= 0):
            raise AgentError('invalid_schedule', 'Delays must be non-negative and intervals positive.')
        item = Schedule(new_id(), agent_id, content, now() + timedelta(seconds=delay), every)

        async def run():
            wait = delay
            while True:
                await asyncio.sleep(wait)
                agent = self._agents.get(agent_id)
                if not agent or not agent.alive:
                    break
                agent.send(Inbound(content, sender='scheduler', role='event', data={'schedule_id': item.id}))
                if every is None:
                    break
                wait = every
                self._schedules[item.id] = (replace(item, next_at=now() + timedelta(seconds=every)),
                                            self._schedules[item.id][1])
            self._schedules.pop(item.id, None)

        self._schedules[item.id] = (item, asyncio.create_task(run(), name=f'miax-schedule:{item.id}'))
        return item

    def cancel_schedule(self, schedule_id: str) -> bool:
        entry = self._schedules.pop(schedule_id, None)
        if entry:
            entry[1].cancel()
        return entry is not None

    def schedules(self, agent_id: str | None = None) -> tuple[Schedule, ...]:
        return tuple(item for item, _ in self._schedules.values() if agent_id is None or item.agent_id == agent_id)
