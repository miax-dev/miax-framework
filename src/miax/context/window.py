"""Per-request window assembly from a centrally owned context."""

from collections.abc import Sequence
from dataclasses import dataclass

from .records import Context, Entry, Memory, Topic, estimate_tokens
from .service import ContextService, TopicView


@dataclass(frozen=True)
class WindowBudget:
    tokens: int = 12000
    summary_share: float = 0.2
    memory_share: float = 0.1
    topic_index_share: float = 0.05
    open_topic_share: float = 0.15
    max_index_topics: int = 40


@dataclass(frozen=True)
class Window:
    """A provider-neutral view of one context for a single request."""

    context: Context
    summary: Entry | None
    entries: tuple[Entry, ...]
    memories: tuple[Memory, ...]
    topic_index: tuple[Topic, ...]
    open_topics: tuple[TopicView, ...]
    # Entries after the summary that did not fit; consolidation should compact them.
    omitted: int
    tokens: int


def _fit(items, cost, budget: int):
    chosen, used = [], 0
    for item in items:
        size = cost(item)
        if used + size > budget:
            break
        chosen.append(item)
        used += size
    return chosen, used


async def assemble(service: ContextService, context_id: str, *, budget: WindowBudget = WindowBudget(),
                   query: str | None = None, open_topics: Sequence[str] = (), topic_index: bool = True,
                   memories: bool = True) -> Window:
    context = await service.context(context_id)
    used = 0
    recent_summary = [item for item in await service.history(context_id, limit=200, newest=True)
                      if item.role == 'summary']
    summary = recent_summary[-1] if recent_summary else None
    if summary and estimate_tokens(summary.content) > budget.tokens * budget.summary_share * 2:
        summary = None
    covered = int(summary.data.get('covers', [0, 0])[1]) if summary else 0
    used += estimate_tokens(summary.content) if summary else 0

    views: list[TopicView] = []
    topic_used = 0
    for topic_id in open_topics:
        view = await service.open_topic(topic_id)
        size = sum(estimate_tokens(item.content) for item in (*view.memories, *view.entries))
        if topic_used + size <= budget.tokens * budget.open_topic_share:
            views.append(view)
            topic_used += size
    used += topic_used

    recalled: list[Memory] = []
    if memories and query:
        result = await service.recall(query, kinds=('memory',), limit=12)
        found = {item.id: item for item in await service.store.get_memories([hit.ref.id for hit in result.hits])}
        chosen, size = _fit([found[hit.ref.id] for hit in result.hits if hit.ref.id in found],
                            lambda item: estimate_tokens(item.content), int(budget.tokens * budget.memory_share))
        recalled, used = chosen, used + size

    index: list[Topic] = []
    if topic_index:
        chosen, size = _fit((await service.topics())[:budget.max_index_topics],
                            lambda item: estimate_tokens(item.title + item.description[:160]),
                            int(budget.tokens * budget.topic_index_share))
        index, used = chosen, used + size

    pending = [item for item in await service.history(context_id, after=covered) if item.role != 'summary']
    recent, size = _fit(reversed(pending), lambda item: estimate_tokens(item.content) + 4, max(budget.tokens - used, 0))
    recent.reverse()
    # Never start inside a tool exchange: a result without its call is meaningless to a model.
    while recent and recent[0].role == 'tool':
        size -= estimate_tokens(recent.pop(0).content) + 4
    return Window(context, summary, tuple(recent), tuple(recalled), tuple(index), tuple(views),
                  len(pending) - len(recent), used + size)
