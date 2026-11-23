"""Context and memory tools offered to agents. Scope keys: `context_id`, `agent_id`."""

from miax.tools.engine import ToolHints
from miax.tools.scoped import ScopedTools

from .records import RecordRef
from .service import ContextService

_STRING = {'type': 'string'}


def context_tools(service: ContextService) -> ScopedTools:
    tools = ScopedTools('miax.context.tools')

    @tools.tool('list_topics', 'List known topics: short titles grouping related memories and history.',
                {'type': 'object', 'additionalProperties': False, 'properties': {}}, hints=ToolHints(read_only=True))
    async def list_topics(scope):
        return [{'id': item.id, 'title': item.title, 'description': item.description}
                for item in await service.topics()]

    @tools.tool('open_topic', 'Read shared memories and this context’s history grouped under one topic.',
                {'type': 'object', 'additionalProperties': False, 'required': ['topic'],
                 'properties': {'topic': {'type': 'string', 'description': 'Topic id or exact title.'}}},
                hints=ToolHints(read_only=True))
    async def open_topic(scope, topic: str):
        found = await service.find_topic(topic)
        view = await service.open_topic(found.id if found else topic)
        context_id = scope.get('context_id')
        return {'title': view.topic.title, 'description': view.topic.description,
                'memories': [item.content for item in view.memories],
                'history': [f'{item.role}: {item.content}' for item in view.entries
                            if item.context_id == context_id],
                'contexts': [{'id': item.id, 'title': item.title, 'kind': item.kind} for item in view.contexts
                             if item.id == context_id]}

    @tools.tool('recall', 'Search shared memories and topics plus this context’s history.',
                {'type': 'object', 'additionalProperties': False, 'required': ['query'],
                 'properties': {'query': _STRING, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 25}}},
                hints=ToolHints(read_only=True))
    async def recall(scope, query: str, limit: int = 8):
        context_id = scope.get('context_id')
        result = await service.recall(query, context_ids=[context_id] if context_id else [], limit=limit)
        return [{'kind': hit.ref.kind, 'id': hit.ref.id, 'content': hit.content[:1500], 'title': hit.title,
                 'when': hit.created_at.isoformat() if hit.created_at else None} for hit in result.hits]

    @tools.tool('remember', 'Store a durable memory. To correct an existing memory, pass its id as supersedes.',
                {'type': 'object', 'additionalProperties': False, 'required': ['content'],
                 'properties': {'content': _STRING, 'kind': {'type': 'string', 'enum': ['fact', 'preference', 'decision', 'commitment']},
                                'topic': _STRING, 'supersedes': _STRING}})
    async def remember(scope, content: str, kind: str = 'fact', topic: str | None = None,
                       supersedes: str | None = None):
        sources = (RecordRef('context', scope['context_id']),) if scope.get('context_id') else ()
        memory = await service.remember(content, kind=kind, supersedes=supersedes, sources=sources,
                                        metadata={'author': scope.get('agent_id')})
        if topic:
            await service.tag((await service.create_topic(topic)).id, RecordRef('memory', memory.id))
        return {'id': memory.id, 'stored': True}

    @tools.tool('forget', 'Mark a memory as forgotten so it is no longer recalled.',
                {'type': 'object', 'additionalProperties': False, 'required': ['id'], 'properties': {'id': _STRING}},
                hints=ToolHints(destructive=True))
    async def forget(scope, id: str):
        await service.forget(id)
        return {'forgotten': id}

    @tools.tool('create_topic', 'Create a topic, optionally grouping the current context under it.',
                {'type': 'object', 'additionalProperties': False, 'required': ['title'],
                 'properties': {'title': _STRING, 'description': _STRING,
                                'include_current_context': {'type': 'boolean'}}})
    async def create_topic(scope, title: str, description: str = '', include_current_context: bool = False):
        topic = await service.create_topic(title, description)
        if include_current_context and scope.get('context_id'):
            await service.tag(topic.id, RecordRef('context', scope['context_id']))
        return {'id': topic.id, 'title': topic.title}

    return tools
