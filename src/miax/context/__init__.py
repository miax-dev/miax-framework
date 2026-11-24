"""Central context and memory service.

Contexts are ordered, append-only histories owned by the service, not by agents.
Memories are durable knowledge promoted from contexts. Topics are overlapping
relevance labels. Storage is replaceable: in-memory, or PostgreSQL with pgvector.
"""

from .consolidation import Completer, ConsolidationPolicy, Consolidator, NeuralCompleter
from .module import APPENDED, CONTEXT_SERVICE, ContextServiceModule
from .recall import Embedder, NeuralEmbedder, NeuralReranker, Reranker, fuse
from .records import (
    Attachment, Candidate, Context, ContextError, Entity, Entry, Memory, NewEntry, RecallHit, RecallResult,
    RecordRef, Relation, Topic,
)
from .service import ContextService, TopicView
from .store import ContextStore, InMemoryStore
from .tools import context_tools
from .window import Window, WindowBudget, assemble

__all__ = [
    'APPENDED', 'CONTEXT_SERVICE', 'Attachment', 'Candidate', 'Completer', 'ConsolidationPolicy', 'Consolidator',
    'Context', 'ContextError', 'ContextService', 'ContextServiceModule', 'ContextStore', 'Embedder', 'Entity',
    'Entry', 'InMemoryStore', 'Memory', 'NeuralCompleter', 'NeuralEmbedder', 'NeuralReranker', 'NewEntry',
    'RecallHit', 'RecallResult', 'RecordRef', 'Relation', 'Reranker', 'Topic', 'TopicView', 'Window',
    'WindowBudget', 'assemble', 'context_tools', 'fuse',
]
