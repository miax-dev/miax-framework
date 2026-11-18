"""Persistent assistant identity and context, independent of interface recordings."""

from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from threading import RLock
from uuid import uuid4

from .agents.tool_agent import Completed, TextDelta, ToolAgent
from .context.builder import ActiveContext, ContextBuilder
from .context.continuity import ContextManager
from .conversation import ConversationRunner
from .memory import MemoryManager
from .messages import Message
from .neural import NeuralEngine
from .providers.base import ModelConnection
from .providers.errors import ProviderError
from .recording import Recorder
from .state.base import StateStore
from .state.records import AssistantIdentity, RecordedTurn, StateError, validate_text
from .tools.engine import ToolEngine

ASSISTANT = 'miax.assistant/1'


@dataclass(frozen=True)
class InteractionResult:
    id: str
    message: Message
    context: ActiveContext
    recording_id: str | None


class PreparedInteraction:
    """A captured input/context/provider. Hosts commit after durable delivery state.

    A clean reply or exhausted stream can be committed. Closing, failing or
    aborting a stream never makes a partial response conversational continuity.
    """

    def __init__(self, runtime: 'AssistantRuntime', identifier: str, history: tuple[Message, ...],
                 agent, connection: ModelConnection, instructions: str, connection_id: str, model: str,
                 context: ActiveContext, source: str | None, recording_id: str | None):
        self.runtime, self.id, self.history = runtime, identifier, history
        self.agent, self.connection, self.instructions = agent, connection, instructions
        self.connection_id, self.model = connection_id, model
        self.context, self.source, self.recording_id = context, source, recording_id
        # Tool activity (ToolStarted/ToolFinished events) for hosts that present progress.
        self.activity: list = []
        self._started = False
        self._reply: Message | None = None
        self._closed = False
        self._limit = min(16000, 64000 - sum(len(item.content) for item in history))

    def _begin(self):
        if self._started or self._closed:
            raise StateError('interaction_exists', 'This interaction has already been started or closed.')
        self._started = True

    def _run(self, stream: bool):
        messages = [Message('system', self.instructions), *self.context.apply(self.history)]
        return self.agent.run(self.runtime.neural, messages, connection=self.connection, model=self.model, stream=stream)

    async def _text(self, stream: bool) -> AsyncIterator[str]:
        async with aclosing(self._run(stream)) as events:
            async for event in events:
                if isinstance(event, TextDelta):
                    yield event.text
                elif not isinstance(event, Completed):
                    self.activity.append(event)

    async def reply(self) -> Message:
        self._begin()
        try:
            content = ''
            async with aclosing(self._text(False)) as chunks:
                async for chunk in chunks:
                    content += chunk
                    if len(content) > self._limit:
                        raise ProviderError('response_too_long', 'The response exceeded the interaction limit.')
            reply = Message('assistant', content)
            self._reply = reply
            return reply
        except BaseException:
            self.abort()
            raise

    def stream(self) -> AsyncIterator[str]:
        self._begin()
        stream = self._text(True)

        async def generate():
            content = ''
            try:
                async with aclosing(stream) as chunks:
                    async for chunk in chunks:
                        content += chunk
                        # Yield the delta first so a host can retain its bounded
                        # partial and apply its own delivery/Stop policy.
                        yield chunk
                        if len(content) > self._limit:
                            raise ProviderError('response_too_long', 'The response exceeded the interaction limit.')
                if not self._closed:
                    self._reply = Message('assistant', content)
            finally:
                if self._reply is None:
                    self.abort()
        return generate()

    def commit(self) -> InteractionResult:
        if self._closed or self._reply is None:
            raise StateError('interaction_incomplete', 'Only a completed interaction can be retained.')
        try:
            owner = self.runtime.identity.id
            referenced = {item.id for item in self.context.references if item.kind == 'conversation'}
            related = tuple(item for item in self.runtime.store.contexts(owner) if item.id in referenced)
            dependencies = tuple(('context' if item.kind == 'conversation' else item.kind, item.id) for item in self.context.references)
            note = self.runtime.contexts.note(owner, self.history[-1].content, self._reply.content, self.source,
                                             related=related, dependencies=dependencies)
            recorded = None
            if self.recording_id is not None:
                recorded = RecordedTurn(self.id, owner, self.recording_id, self.history[-1].content,
                                        self._reply.content, self.connection_id, self.model, self.runtime.store.clock())
            self.runtime.store.commit_interaction(owner, self.id, note, recorded,
                max_notes=self.runtime.contexts.policy.max_notes,
                oldest=self.runtime.store.clock() - self.runtime.contexts.policy.max_age_seconds,
                versions=tuple(('context' if item.kind == 'conversation' else item.kind, item.id, item.version)
                               for item in self.context.references))
            return InteractionResult(self.id, self._reply, self.context, self.recording_id)
        finally:
            self.abort()

    def abort(self):
        """Discard retention eligibility; the host cancels/closes active generation."""
        self._closed = True
        with self.runtime._lock:
            self.runtime._active.discard(self.id)


class AssistantRuntime:
    """One assistant's stateful capabilities; model invocations stay short-lived."""

    def __init__(self, identity: AssistantIdentity, conversation: ConversationRunner, store: StateStore,
                 *, contexts: ContextManager | None = None, memories: MemoryManager | None = None,
                 context_builder: ContextBuilder | None = None, tools: ToolEngine | None = None, agent=None,
                 neural: NeuralEngine | None = None):
        self.identity, self.conversation, self.store = identity, conversation, store
        # Tools may be attached later, for example when a Tool Engine becomes active.
        self.tools = tools
        self.neural = neural if neural is not None else NeuralEngine()
        # Custom agents use ToolAgent's run(neural, messages, connection=, model=, stream=) contract.
        self.agent = agent
        self.contexts = contexts or ContextManager(store)
        self.memories = memories or MemoryManager(store)
        self.context_builder = context_builder or ContextBuilder(self.contexts, self.memories)
        self.recorder = Recorder(store)
        self._active: set[str] = set()
        self._lock = RLock()
        self._open = False

    def open(self):
        self.store.open()
        try:
            self.store.identify(self.identity)
        except BaseException:
            self.store.close()
            raise
        self._open = True

    def close(self):
        with self._lock:
            if self._active:
                raise StateError('assistant_busy', 'Close active interactions before closing assistant state.')
            self.store.close()
            self._open = False

    def prepare(self, history: Sequence[Message], *, connection_id: str, model: str,
                interaction_id: str | None = None, source: str | None = None,
                recording_id: str | None = None) -> PreparedInteraction:
        with self._lock:
            if not self._open:
                raise StateError('state_unavailable', 'Assistant state is unavailable.')
            captured = tuple(history)
            if (not captured or len(captured) > 64 or captured[-1].role != 'user'
                    or any(item.role not in {'user', 'assistant'} or not item.content.strip() or len(item.content) > 16000 for item in captured)
                    or sum(len(item.content) for item in captured) >= 64000):
                raise StateError('invalid_state', 'Invalid interaction history or message limits.')
            identifier = validate_text(interaction_id or uuid4().hex, 128, 'Interaction ID')
            if identifier in self._active or self.store.processed(self.identity.id, identifier):
                raise StateError('interaction_exists', 'This interaction has already been started or completed.')
            if recording_id is not None:
                self.store.recording(self.identity.id, recording_id)
            connection = self.conversation.connections.get(connection_id)
            if connection is None:
                raise ProviderError('connection_not_available', 'The selected connection is no longer available.')
            if source is not None:
                source = validate_text(source, 256, "Source reference")
            context = self.context_builder.build(self.identity.id, captured)
            agent = self.agent if self.agent is not None else ToolAgent(self.tools)
            prepared = PreparedInteraction(self, identifier, captured, agent, connection,
                                           self.conversation.instructions, connection_id, model, context, source, recording_id)
            self._active.add(identifier)
            return prepared

    async def interact(self, content: str | Sequence[Message], *, connection_id: str, model: str,
                       interaction_id: str | None = None, recording_id: str | None = None) -> InteractionResult:
        history = [Message('user', content)] if isinstance(content, str) else content
        prepared = self.prepare(history, connection_id=connection_id, model=model,
                                interaction_id=interaction_id, recording_id=recording_id)
        try:
            await prepared.reply()
            return prepared.commit()
        finally:
            prepared.abort()

    async def reply(self, history: Sequence[Message], *, connection_id: str, model: str) -> Message:
        """Stateful text execution for interface adapters supplying a history."""
        result = await self.interact(history, connection_id=connection_id, model=model)
        return result.message
