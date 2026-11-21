"""MIAX Neural Engine: submit and own independent inference requests."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from miax.identity import Identity, IdentityError, IdentityRegistry
from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import SettingValue, supports_discovery
from miax.neural.catalog.catalog import ModelCatalog, ModelReference, Offering, ResolvedModel, ResolutionError, SelectionRejection
from .request import InferenceFailure, InferenceOperation, RequestHandle

NEURAL_ENGINE = 'miax.neural/1'
REQUEST_TYPE = 'miax.neural.request/1'


@dataclass(frozen=True)
class DiscoveryResult:
    connection_id: str
    offerings: tuple[Offering, ...] = ()
    error: InferenceFailure | None = None


class NeuralEngine:
    """Own live connections and requests, not conversation or orchestration."""

    def __init__(self, connections: Mapping[str, ModelConnection] | None = None, *,
                 catalog: ModelCatalog | None = None, observer_buffer: int = 64,
                 identities: IdentityRegistry | None = None, authority: Identity | None = None):
        if not isinstance(observer_buffer, int) or isinstance(observer_buffer, bool) or observer_buffer < 1:
            raise ValueError('observer_buffer must be a positive integer.')
        if (identities is None) != (authority is None):
            raise ValueError('Neural Engine requires both an identity registry and a module authority.')
        # Direct use has a private registry. Module start binds the shared one.
        if identities is None:
            identities = IdentityRegistry()
            authority = identities.root
        assert authority is not None
        self._ensure_request_type(identities, authority)
        self.identities, self.authority = identities, authority
        self.connections: dict[str, ModelConnection] = dict(connections or {})
        self.catalog = catalog
        self._observer_buffer = observer_buffer
        self._requests: set[RequestHandle] = set()
        self._closed = False

    def replace(self, connections: Mapping[str, ModelConnection]) -> None:
        # Configuration readers can share this stable mapping.
        captured = dict(connections)
        self.connections.clear()
        self.connections.update(captured)

    async def discover(self, connection_ids: Sequence[str] | None = None) -> tuple[DiscoveryResult, ...]:
        """Explicit metadata-only discovery. Failure never replaces a good catalog with emptiness."""
        if self._closed:
            raise ProviderError('engine_closed', 'The Neural Engine is closed.')
        if self.catalog is None:
            raise ProviderError('catalog_not_configured', 'The host has not supplied a model catalog.')
        captured = dict(self.connections)

        async def inspect(identifier: str) -> DiscoveryResult:
            connection = captured.get(identifier)
            if connection is None:
                return DiscoveryResult(identifier, error=InferenceFailure('connection_not_available', 'Connection is not configured.'))
            if not supports_discovery(connection.provider):
                return DiscoveryResult(identifier, error=InferenceFailure('discovery_unsupported', 'This adapter does not report inference capabilities.'))
            try:
                models = await connection.provider.discover()
            except ProviderError as error:
                return DiscoveryResult(identifier, error=InferenceFailure(error.code, str(error)))
            offerings = self.catalog.refresh(identifier, models)
            return DiscoveryResult(identifier, offerings)

        identifiers = tuple(dict.fromkeys(connection_ids if connection_ids is not None else captured))
        return tuple(await asyncio.gather(*(inspect(identifier) for identifier in identifiers)))

    async def resolve(self, reference: ModelReference, *, operation: str = 'text.generate',
                      settings: Mapping[str, SettingValue] | None = None,
                      features: Sequence[str] = ()) -> ResolvedModel:
        """Choose before submission, preserving identity and all explicit constraints."""
        if self._closed:
            raise ProviderError('engine_closed', 'The Neural Engine is closed.')
        if self.catalog is None:
            raise ProviderError('catalog_not_configured', 'The host has not supplied a model catalog.')
        captured, excluded = dict(self.connections), {}
        while True:
            selected = self.catalog.resolve(reference, captured, operation=operation,
                                            settings=settings, features=features, excluded=excluded)
            provider = selected.connection.provider
            try:
                if not supports_discovery(provider):
                    raise ProviderError('capability_unknown', 'This adapter cannot verify inference capabilities.')
                if selected.offering.discovery_identity is not None:
                    advertised = next((model for model in await provider.discover()
                                       if model.id == selected.offering.provider_model), None)
                    if advertised is None:
                        raise ProviderError('model_not_available', 'The selected offering is no longer advertised.')
                    if self.catalog.observed_identity(advertised) != selected.offering.discovery_identity:
                        raise ProviderError('identity_changed', 'The reported model or variant changed; refresh the catalog.')
                capabilities = await provider.capabilities(selected.offering.provider_model)
                capabilities.check(operation, settings or {}, features=features)
            except ProviderError as error:
                rejection = SelectionRejection(selected.offering.id, selected.connection.id, error.code, str(error))
                if error.code not in {
                    'provider_unavailable', 'provider_timeout', 'model_not_available', 'provider_busy',
                    'capability_unknown', 'capability_unsupported', 'setting_unknown', 'setting_unsupported', 'setting_fixed',
                    'identity_changed',
                }:
                    raise ResolutionError(reference, (*selected.rejections, rejection), code=error.code) from None
                excluded[selected.offering.id] = rejection
                continue
            return replace(selected, offering=replace(selected.offering, capabilities=capabilities))

    def bind(self, identities: IdentityRegistry, authority: Identity) -> None:
        """Use Core's registry and this module's authority for later requests."""
        if self._requests and (identities is not self.identities or authority != self.authority):
            raise ProviderError('engine_active', 'Bind the identity registry before submitting requests.')
        self._ensure_request_type(identities, authority)
        self.identities, self.authority = identities, authority

    def _ensure_request_type(self, identities: IdentityRegistry, authority: Identity) -> None:
        try:
            current = identities.definition(REQUEST_TYPE)
        except IdentityError as error:
            if error.code != 'unknown_type':
                raise
            identities.register_type(REQUEST_TYPE, authority=authority, can_issue=False, durable=False)
            return
        if current.can_issue or current.durable:
            raise ProviderError('invalid_identity', 'Inference requests cannot issue identities or outlive the process.')

    def infer[Output, Delta](self, operation: InferenceOperation[Output, Delta]) -> RequestHandle[Output, Delta]:
        """Submit now on the running event loop; observation never starts work."""
        if self._closed:
            raise ProviderError('engine_closed', 'The Neural Engine is closed.')
        identity = self.identities.issue(REQUEST_TYPE, issuer=self.authority)
        handle = RequestHandle(operation, observer_buffer=self._observer_buffer, identity=identity,
                               identities=self.identities, issuer=self.authority)
        self._requests.add(handle)
        handle._task.add_done_callback(lambda _task: self._requests.discard(handle))
        return handle

    async def aclose(self) -> None:
        """Stop accepting work, cancel active requests and await their cleanup."""
        self._closed = True
        requests = tuple(self._requests)
        await asyncio.gather(*(request.aclose() for request in requests))
