"""Internal helpers: a model with a narrow instruction, some tools and a short private transcript."""

from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
import inspect
from uuid import uuid4

from miax.neural.text.messages import Message
from miax.tools import ToolEngine, ToolOffer
from miax.tools.loop import Model

from .adapters import AgentOutput
from .delegation import ModelNeeds

MAX_SESSIONS = 32
MAX_MESSAGES = 200


def _not_agent_tools(tool) -> bool:
    return tool.provider_id != 'miax.agents'


class Helper:
    """An agent that runs the tool loop with its own instructions.

    ``model`` may be a callable so the helper uses whichever model is chosen when it
    runs. ``resolve_model`` turns an exact model name into a model, and
    ``resolve_needs`` chooses one for ``ModelNeeds``; either may be async. Helpers
    cannot delegate further unless ``offer`` allows the agents tools.
    """

    def __init__(self, id: str, name: str, description: str, instructions: str, *, tools: ToolEngine,
                 model: Model | Callable[[], Model], offer: ToolOffer | None = None, max_steps: int = 24,
                 resolve_model: Callable[[str], Model | Awaitable[Model]] | None = None,
                 resolve_needs: Callable[[ModelNeeds], Model | Awaitable[Model]] | None = None):
        self.id, self.name, self.description, self.instructions = id, name, description, instructions
        self.tools, self._model, self.max_steps = tools, model, max_steps
        self._resolve_model, self._resolve_needs = resolve_model, resolve_needs
        self.offer = offer or ToolOffer(allow=_not_agent_tools)
        self._sessions: OrderedDict[str, list[Message]] = OrderedDict()

    @property
    def supports_model_selection(self) -> bool:
        return self._resolve_model is not None

    @property
    def supports_model_requirements(self) -> bool:
        return self._resolve_needs is not None

    def available(self) -> bool:
        return True

    @property
    def model(self) -> Model:
        return self._model if hasattr(self._model, 'generate') else self._model()

    async def run(self, instruction: str, *, session: str | None = None, cwd: str | None = None, model: str | None = None,
                  needs: ModelNeeds | None = None) -> AsyncIterator[AgentOutput]:
        if model is not None and self._resolve_model is None:
            yield AgentOutput('error', f'{self.name} does not support selecting a model.')
            return
        if cwd:
            yield AgentOutput('error', f'{self.name} does not accept a working directory.')
            return
        if needs is not None and self._resolve_needs is None:
            yield AgentOutput('error', f'{self.name} does not choose models by need.')
            return
        try:
            selected = (self._resolve_model(model) if model is not None else
                        self._resolve_needs(needs) if needs is not None else self.model)
            if inspect.isawaitable(selected):
                selected = await selected
        except Exception as error:
            message = getattr(error, 'message', None) or str(error) or 'No model could be chosen.'
            yield AgentOutput('error', message)
            return
        session = session if session in self._sessions else uuid4().hex
        history = self._sessions.pop(session, [])
        self._sessions[session] = history
        while len(self._sessions) > MAX_SESSIONS:
            self._sessions.popitem(last=False)
        yield AgentOutput('session', session)
        history.append(Message('user', instruction))
        messages = [Message('system', self.instructions), *history]
        async for event in self.tools.converse(selected, messages, offer=self.offer, max_steps=self.max_steps):
            if event.kind == 'tool_call':
                yield AgentOutput('tool', event.data['name'], {'arguments': event.data['arguments']})
            elif event.kind == 'message' and event.data['text'] and not event.data['final']:
                yield AgentOutput('text', event.data['text'])
            elif event.kind == 'finished':
                history.extend(event.data['messages'])
                del history[:-MAX_MESSAGES]
                if event.data['stopped']:
                    yield AgentOutput('error', f'{self.name} reached its step limit.')
                else:
                    yield AgentOutput('result', event.data['text'])
