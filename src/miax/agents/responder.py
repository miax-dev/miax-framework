"""A fast responder in front of a deeper agent.

The fast model answers at once from a small window. The deep agent then continues
from that reply: it may act, extend or explicitly revise it, or stay silent with
``<no-follow-up/>``.
"""

from collections.abc import Mapping
import logging
from typing import Any, Literal

from miax.context import NewEntry, WindowBudget, assemble
from miax.neural import InferenceDelta, ObserverLagged, TextGeneration

from .agent import NO_FOLLOW_UP, AgentEvent, render_window
from .profiles import ModelChoice
from .runtime import AgentRuntime

log = logging.getLogger(__name__)

type ResponderMode = Literal['dual', 'deep_only', 'fast_only']

FAST_INSTRUCTIONS = (
    'Give a brief, natural first reply to the latest message. If it needs tools, research or more thought, '
    'acknowledge it and say what you are about to do; a deeper process will follow up. Never claim that an '
    'action has been done.')

FOLLOW_UP = (
    'A quick first reply to the latest message has already been given (the last assistant message). Continue '
    'from it: use tools if needed and complete the answer without repeating it. If you change or correct the '
    'quick reply, say so explicitly. If the quick reply fully answered and nothing more is needed, reply with '
    f'exactly {NO_FOLLOW_UP}')


class Responder:
    def __init__(self, runtime: AgentRuntime, agent_id: str, *, fast: ModelChoice | None = None,
                 mode: ResponderMode = 'dual', instructions: str = FAST_INSTRUCTIONS,
                 budget: WindowBudget = WindowBudget(tokens=3000, memory_share=0.15, topic_index_share=0)):
        self.runtime, self.agent_id, self.fast, self.mode = runtime, agent_id, fast, mode
        self.instructions, self.budget = instructions, budget

    def effective_mode(self) -> ResponderMode:
        deep = self.runtime.agent(self.agent_id).profile.model
        if self.fast is None or (self.mode == 'dual' and (self.fast.connection, self.fast.model) ==
                                 (deep.connection, deep.model)):
            return 'deep_only'
        return self.mode

    async def respond(self, content: str, *, sender: str = 'user', data: Mapping[str, Any] | None = None,
                      request_id: str | None = None
                      ) -> str | None:
        """Record the message, give the fast reply if any, then hand over to the deep agent."""
        mode = self.effective_mode()
        if mode == 'deep_only':
            self.runtime.send(self.agent_id, content, sender=sender, data=data, request_id=request_id)
            return None
        agent = self.runtime.agent(self.agent_id)
        contexts = self.runtime.contexts
        recorded_data = {**dict(data or {}), **({'request_id': request_id} if request_id else {})}
        await contexts.append(agent.context_id, [NewEntry('user', content, author=sender, data=recorded_data)],
                              agent_id=agent.id)
        reply = None
        try:
            reply = await self._fast(agent.context_id, content, request_id)
        except Exception as error:
            log.warning('Fast responder failed: %s', type(error).__name__,
                        extra={'event': 'agent.fast_responder_failed', 'attributes': {
                            'code': getattr(error, 'code', type(error).__name__)}})
            self.runtime._emit(AgentEvent(agent.id, 'error', {'responder': 'fast', 'message': str(error)},
                                          request_id=request_id))
        if reply:
            await contexts.append(agent.context_id, [NewEntry('assistant', reply, author='fast-responder',
                                                              data={'responder': 'fast'})], agent_id=agent.id)
            self.runtime._emit(AgentEvent(agent.id, 'message', {'text': reply, 'final': mode == 'fast_only',
                                                                'responder': 'fast'}, request_id=request_id))
        if mode == 'dual' or not reply:
            self.runtime.send(self.agent_id, content, sender=sender, data=data, recorded=True,
                              guidance=FOLLOW_UP if reply else None, request_id=request_id)
        return reply

    async def _fast(self, context_id: str, query: str, request_id: str | None) -> str:
        window = await assemble(self.runtime.contexts, context_id, budget=self.budget, query=query,
                                topic_index=False)
        handle = self.runtime.neural.infer(TextGeneration(
            self.runtime.connection(self.fast.connection), self.fast.model,
            render_window(self.instructions, window), (), settings=self.fast.settings))
        try:
            async for event in handle.events():
                if isinstance(event, InferenceDelta) and isinstance(event.delta, str):
                    self.runtime._emit(AgentEvent(self.agent_id, 'delta', {'text': event.delta, 'responder': 'fast'},
                                                  request_id=request_id))
        except ObserverLagged:
            pass
        return (await handle.result()).content.strip()
