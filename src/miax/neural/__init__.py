"""MIAX Neural Engine."""

from miax.neural.catalog.catalog import (
    CatalogEntry, ModelCatalog, ModelReference, Offering, ResolvedModel,
    ResolutionError, SelectionRejection,
)
from .engine import NEURAL_ENGINE, DiscoveryResult, NeuralEngine
from miax.neural.providers.capabilities import (
    AppliedSetting, Capabilities, Cost, DiscoveryProvider, InferenceProvider, InferenceReceipt,
    ProviderModel, ProviderReceipt, SettingCapability, Usage,
)
from .module import NeuralEngineModule
from .request import (
    InferenceCancelled, InferenceDelta, InferenceEvent, InferenceFailure,
    InferenceOperation, InferenceSnapshot, ObserverLagged, RequestHandle,
    ReceiptUpdate, RequestReceipt, RequestStatus,
)
from miax.neural.text.generation import TextGeneration
from miax.neural.vectors.operations import TextEmbedding, Reranking
from miax.neural.speech.operations import SpeechTranscription, SpeechSynthesis
from miax.neural.speech.contracts import TranscriptionProvider, SynthesisProvider
from miax.neural.vectors.contracts import EmbeddingVector, RankedDocument, EmbeddingProvider, RerankingProvider
from miax.neural.catalog.matching import (
    MatchAssessment, MatchContext, MatchEvidence, MatchState, MatchVerdict, ModelMatch, ModelMatcher,
)

__all__ = [
    'NEURAL_ENGINE', 'NeuralEngine', 'NeuralEngineModule', 'InferenceOperation',
    'RequestHandle', 'InferenceSnapshot', 'InferenceDelta', 'InferenceEvent',
    'InferenceFailure', 'InferenceCancelled', 'ObserverLagged', 'RequestStatus',
    'RequestReceipt', 'TextGeneration',
    'ReceiptUpdate', 'InferenceReceipt', 'ProviderReceipt', 'Usage', 'Cost',
    'Capabilities', 'SettingCapability', 'AppliedSetting', 'InferenceProvider', 'ProviderModel',
    'ModelCatalog', 'CatalogEntry', 'Offering', 'ModelReference', 'ResolvedModel',
    'ResolutionError', 'SelectionRejection', 'DiscoveryResult',
    'MatchAssessment', 'MatchContext', 'MatchEvidence', 'MatchState', 'MatchVerdict',
    'ModelMatch', 'ModelMatcher',
    'TextEmbedding', 'Reranking', 'EmbeddingVector', 'RankedDocument', 'EmbeddingProvider', 'RerankingProvider',
    'DiscoveryProvider',
    'SpeechTranscription', 'SpeechSynthesis', 'TranscriptionProvider', 'SynthesisProvider',
]
