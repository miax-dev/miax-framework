"""Host-located model catalog. Identity is evidence, not a name-similarity guess."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Literal
from uuid import uuid4

from miax.identity import IdentityRegistry
from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import (
    Capabilities, ProviderModel, SettingCapability, SettingValue, capture_settings,
)
from miax.neural.catalog.match_records import MatchAssessment, MatchContext, MatchEvidence, ModelMatch

type CatalogKind = Literal['family', 'model', 'variant']
CATALOG_ROW_TYPE = 'miax.neural.catalog/1'


@dataclass(frozen=True)
class CatalogEntry:
    id: str
    kind: CatalogKind
    name: str
    parent_id: str | None = None
    identity: str | None = None
    original: bool | None = None


@dataclass(frozen=True)
class Offering:
    id: str
    variant_id: str
    connection_id: str
    provider_model: str
    capabilities: Capabilities = field(default_factory=Capabilities)
    available: bool = True
    observed_at: str | None = None
    properties: Mapping[str, SettingValue] = field(default_factory=dict)
    discovery_identity: str | None = None

    def __post_init__(self):
        object.__setattr__(self, 'properties', capture_settings(self.properties))


@dataclass(frozen=True)
class ModelReference:
    """Exact catalog identity, optionally constrained to ordered connections."""

    id: str
    providers: tuple[str, ...] = ()
    requirements: Mapping[str, SettingValue] = field(default_factory=dict)

    def __post_init__(self):
        if not self.id or any(not isinstance(provider, str) or not provider for provider in self.providers):
            raise ValueError('Catalog and provider references must be nonempty strings.')
        object.__setattr__(self, 'providers', tuple(dict.fromkeys(self.providers)))
        object.__setattr__(self, 'requirements', capture_settings(self.requirements))


@dataclass(frozen=True)
class SelectionRejection:
    offering_id: str | None
    connection_id: str | None
    criterion: str
    reason: str


class ResolutionError(ProviderError):
    def __init__(self, reference: ModelReference, rejections: Sequence[SelectionRejection], *,
                 code: str = 'selection_unavailable'):
        self.reference = reference
        self.rejections = tuple(rejections)
        explanation = '; '.join(
            f'{item.connection_id or "catalog"}/{item.offering_id or reference.id}: '
            f'{item.criterion}: {item.reason}' for item in rejections)
        super().__init__(code, f'Cannot resolve catalog reference {reference.id!r}. {explanation}')


@dataclass(frozen=True)
class ResolvedModel:
    reference: ModelReference
    model: CatalogEntry
    variant: CatalogEntry
    offering: Offering
    connection: ModelConnection
    rejections: tuple[SelectionRejection, ...] = ()


def _capabilities_json(capabilities: Capabilities) -> str:
    return json.dumps({
        'operations': dict(capabilities.operations), 'features': dict(capabilities.features),
        'settings': {name: {'state': capability.state, 'value': capability.value}
                     for name, capability in capabilities.settings.items()}}, allow_nan=False)


def _read_capabilities(data: str) -> Capabilities:
    body = json.loads(data)
    return Capabilities(body['operations'], {
        name: SettingCapability(item['state'], tuple(item['value']) if isinstance(item['value'], list) else item['value'])
        for name, item in body['settings'].items()}, body['features'])


class ModelCatalog:
    """One explicit SQLite file (or :memory:), no background discovery or sync."""

    def __init__(self, path: str | Path, identities: IdentityRegistry | None = None):
        import sqlite3

        if identities is not None and identities.path is None:
            raise ValueError('Catalog row identities require a saved registry.')
        self.path = str(path)
        self.identities = identities
        self._db = sqlite3.connect(self.path)
        self._db.row_factory = sqlite3.Row
        self._db.execute('PRAGMA foreign_keys = ON')
        version = self._db.execute('PRAGMA user_version').fetchone()[0]
        if version not in {0, 1, 2}:
            self._db.close()
            raise ValueError('Unsupported Neural Engine catalog schema version.')
        self._db.executescript('''
            CREATE TABLE IF NOT EXISTS entries (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL,
                parent_id TEXT REFERENCES entries(id) ON UPDATE CASCADE,
                identity TEXT, original INTEGER,
                UNIQUE(kind, parent_id, identity)
            );
            CREATE TABLE IF NOT EXISTS offerings (
                id TEXT PRIMARY KEY,
                variant_id TEXT NOT NULL REFERENCES entries(id) ON UPDATE CASCADE,
                connection_id TEXT NOT NULL, provider_model TEXT NOT NULL,
                capabilities TEXT NOT NULL, available INTEGER NOT NULL,
                observed_at TEXT, properties TEXT NOT NULL, discovery_identity TEXT
            );
            CREATE TABLE IF NOT EXISTS aliases (
                namespace TEXT NOT NULL, value TEXT NOT NULL,
                entry_id TEXT NOT NULL REFERENCES entries(id) ON UPDATE CASCADE,
                PRIMARY KEY(namespace, value)
            );
            CREATE TABLE IF NOT EXISTS model_matches (
                id TEXT PRIMARY KEY,
                source_model_id TEXT NOT NULL REFERENCES entries(id) ON UPDATE CASCADE,
                target_model_id TEXT NOT NULL REFERENCES entries(id) ON UPDATE CASCADE,
                source_snapshot TEXT NOT NULL, target_snapshot TEXT NOT NULL,
                assessment TEXT NOT NULL, state TEXT NOT NULL,
                created_at TEXT NOT NULL, reviewed_at TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS accepted_model_match_source
                ON model_matches(source_model_id) WHERE state='accepted';
            PRAGMA user_version = 2;
        ''')
        if identities is not None:
            try:
                identities.register_type(CATALOG_ROW_TYPE, authority=identities.root, can_issue=False, durable=True)
            except Exception:
                self._db.close()
                raise

    def _new_id(self) -> str:
        """Mint a durable row identity, or a local key when no registry was supplied.

        The catalog ``identity`` column is weight evidence and is not this key.
        """
        if self.identities is None:
            return uuid4().hex
        return str(self.identities.issue(CATALOG_ROW_TYPE, issuer=self.identities.root))

    def close(self) -> None:
        self._db.close()

    @staticmethod
    def observed_identity(model: ProviderModel) -> str:
        return json.dumps((model.canonical_model, model.variant, model.original))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def get(self, identifier: str) -> CatalogEntry:
        row = self._db.execute('SELECT * FROM entries WHERE id = ?', (identifier,)).fetchone()
        if row is None:
            raise KeyError(identifier)
        return CatalogEntry(row['id'], row['kind'], row['name'], row['parent_id'], row['identity'],
                            bool(row['original']) if row['original'] is not None else None)

    def entries(self, kind: CatalogKind | None = None) -> tuple[CatalogEntry, ...]:
        rows = self._db.execute('SELECT id FROM entries WHERE (? IS NULL OR kind = ?) ORDER BY id', (kind, kind))
        return tuple(self.get(row['id']) for row in rows)

    def put(self, entry: CatalogEntry) -> None:
        if not entry.id or not entry.name or entry.kind not in {'family', 'model', 'variant'}:
            raise ValueError('A catalog entry needs an ID, kind and name.')
        if self._db.execute('SELECT 1 FROM offerings WHERE id=?', (entry.id,)).fetchone():
            raise ValueError('Catalog entry and offering IDs must be distinct.')
        existing = self._db.execute('SELECT kind FROM entries WHERE id = ?', (entry.id,)).fetchone()
        if existing and existing['kind'] != entry.kind:
            raise ValueError('A catalog ID cannot change kind.')
        parent_kind = {'model': 'family', 'variant': 'model'}.get(entry.kind)
        if parent_kind:
            if entry.parent_id is None or self.get(entry.parent_id).kind != parent_kind:
                raise ValueError(f'{entry.kind} must belong to a {parent_kind}.')
        elif entry.parent_id is not None:
            raise ValueError('A family cannot have a parent.')
        with self._db:
            self._put(entry)

    def _put(self, entry: CatalogEntry) -> None:
        self._db.execute('''INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET name=excluded.name, parent_id=excluded.parent_id,
                identity=excluded.identity, original=excluded.original''',
                         (entry.id, entry.kind, entry.name, entry.parent_id, entry.identity, entry.original))

    def set_alias(self, identifier: str, namespace: str, value: str) -> None:
        self.get(identifier)
        if not namespace or not value:
            raise ValueError('Alias namespace and value must be nonempty.')
        with self._db:
            self._db.execute('''INSERT INTO aliases VALUES (?, ?, ?)
                ON CONFLICT(namespace, value) DO UPDATE SET entry_id=excluded.entry_id''',
                             (namespace, value, identifier))

    def alias(self, namespace: str, value: str) -> CatalogEntry:
        row = self._db.execute('SELECT entry_id FROM aliases WHERE namespace=? AND value=?', (namespace, value)).fetchone()
        if row is None:
            raise KeyError((namespace, value))
        return self.get(row['entry_id'])

    def aliases(self, identifier: str) -> tuple[tuple[str, str], ...]:
        return tuple((row['namespace'], row['value']) for row in self._db.execute(
            'SELECT namespace, value FROM aliases WHERE entry_id=? ORDER BY namespace, value', (identifier,)))

    def rekey(self, identifier: str, new_id: str) -> None:
        """Explicit synchronization hook; children and aliases follow atomically."""
        self.get(identifier)
        if not new_id:
            raise ValueError('The replacement ID cannot be empty.')
        if self._db.execute('SELECT 1 FROM offerings WHERE id=?', (new_id,)).fetchone():
            raise ValueError('Catalog entry and offering IDs must be distinct.')
        with self._db:
            self._db.execute('UPDATE entries SET id=? WHERE id=?', (new_id, identifier))

    def rekey_offering(self, identifier: str, new_id: str) -> None:
        if not new_id or not any(offering.id == identifier for offering in self.offerings()):
            raise ValueError('Rekeying requires an existing offering and a nonempty new ID.')
        if self._db.execute('SELECT 1 FROM entries WHERE id=?', (new_id,)).fetchone():
            raise ValueError('Catalog entry and offering IDs must be distinct.')
        with self._db:
            self._db.execute('UPDATE offerings SET id=? WHERE id=?', (new_id, identifier))

    def canonical_model(self, identifier: str) -> CatalogEntry:
        """Follow caller-approved model links without changing any stored ID."""
        seen = set()
        while identifier not in seen:
            seen.add(identifier)
            entry = self.get(identifier)
            if entry.kind != 'model':
                raise ValueError('Model matching requires model IDs, not variants or offerings.')
            row = self._db.execute(
                "SELECT target_model_id FROM model_matches WHERE source_model_id=? AND state='accepted'",
                (identifier,)).fetchone()
            if row is None:
                return entry
            identifier = row['target_model_id']
        raise ProviderError('catalog_identity_cycle', 'Approved model identity links contain a cycle.')

    def _match_snapshot(self, identifier: str) -> str:
        root = self.canonical_model(identifier)
        if root.id != identifier:
            raise ProviderError('match_conflict', 'Use the current canonical model when proposing a match.')
        members = [entry for entry in self.entries('model') if self.canonical_model(entry.id).id == identifier]
        member_ids = {entry.id for entry in members}
        variants = [entry for entry in self.entries('variant') if entry.parent_id in member_ids]
        variant_ids = {entry.id for entry in variants}
        return json.dumps({
            'models': [{'id': entry.id, 'name': entry.name, 'identity': entry.identity,
                        'family': self.get(entry.parent_id).name, 'aliases': self.aliases(entry.id)}
                       for entry in members],
            'variants': [{'id': entry.id, 'name': entry.name, 'identity': entry.identity,
                          'model_id': entry.parent_id, 'original': entry.original,
                          'aliases': self.aliases(entry.id)} for entry in variants],
            'offerings': [{'id': item.id, 'variant_id': item.variant_id, 'connection_id': item.connection_id,
                           'provider_model': item.provider_model, 'available': item.available,
                           'discovery_identity': item.discovery_identity}
                          for item in self.offerings() if item.variant_id in variant_ids],
        }, sort_keys=True, allow_nan=False)

    def match_context(self, source_model_id: str, target_model_id: str) -> MatchContext:
        if source_model_id == target_model_id:
            raise ValueError('A match needs two distinct models.')
        return MatchContext(source_model_id, target_model_id,
                            self._match_snapshot(source_model_id), self._match_snapshot(target_model_id))

    def _check_match_context(self, context: MatchContext) -> None:
        try:
            current = self.match_context(context.source_model_id, context.target_model_id)
        except (KeyError, ValueError, ProviderError) as error:
            if isinstance(error, ProviderError) and error.code != 'match_conflict':
                raise
            raise ProviderError('match_stale', 'The candidate model identities changed; request a new assessment.') from None
        if context != current:
            raise ProviderError('match_stale', 'Candidate metadata changed; request a new assessment.')

    def propose_match(self, context: MatchContext, assessment: MatchAssessment) -> ModelMatch:
        """Persist a judgment only; discovery and inference never accept it."""
        if not isinstance(context, MatchContext) or not isinstance(assessment, MatchAssessment):
            raise ValueError('A proposal needs captured model context and a match assessment.')
        body = {
            'verdict': assessment.verdict, 'reason': assessment.reason,
            'evidence': [{'source': item.source, 'excerpt': item.excerpt,
                          'observed_at': item.observed_at.isoformat()} for item in assessment.evidence],
            'inference_request_id': assessment.inference_request_id,
            'connection_id': assessment.connection_id, 'requested_model': assessment.requested_model,
            'reported_model': assessment.reported_model,
        }
        identifier, now = self._new_id(), datetime.now(UTC).isoformat()
        with self._db:
            self._db.execute('BEGIN IMMEDIATE')
            self._check_match_context(context)
            self._db.execute('INSERT INTO model_matches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                             (identifier, context.source_model_id, context.target_model_id,
                              context.source_snapshot, context.target_snapshot, json.dumps(body, allow_nan=False),
                              'pending', now, None))
        return self.get_match(identifier)

    def get_match(self, identifier: str) -> ModelMatch:
        row = self._db.execute('SELECT * FROM model_matches WHERE id=?', (identifier,)).fetchone()
        if row is None:
            raise KeyError(identifier)
        body = json.loads(row['assessment'])
        evidence = tuple(MatchEvidence(item['source'], item['excerpt'], datetime.fromisoformat(item['observed_at']))
                         for item in body.pop('evidence'))
        return ModelMatch(
            row['id'], MatchContext(row['source_model_id'], row['target_model_id'],
                                    row['source_snapshot'], row['target_snapshot']),
            MatchAssessment(evidence=evidence, **body), row['state'], datetime.fromisoformat(row['created_at']),
            datetime.fromisoformat(row['reviewed_at']) if row['reviewed_at'] is not None else None)

    def matches(self) -> tuple[ModelMatch, ...]:
        return tuple(self.get_match(row['id']) for row in
                     self._db.execute('SELECT id FROM model_matches ORDER BY created_at, id'))

    def review_match(self, identifier: str, decision: Literal['accept', 'reject', 'revoke']) -> ModelMatch:
        """Explicitly accept/reject a proposal or revoke its model-only link."""
        if decision not in {'accept', 'reject', 'revoke'}:
            raise ValueError('Unknown match review decision.')
        with self._db:
            self._db.execute('BEGIN IMMEDIATE')
            proposal = self.get_match(identifier)
            if proposal.state != ('accepted' if decision == 'revoke' else 'pending'):
                raise ProviderError('match_conflict', 'This proposal cannot transition from its current review state.')
            if decision == 'accept':
                if proposal.assessment.verdict != 'same':
                    raise ProviderError('match_conflict', 'Only an evidence-backed same-model proposal can be accepted.')
                self._check_match_context(proposal.context)
            state = {'accept': 'accepted', 'reject': 'rejected', 'revoke': 'revoked'}[decision]
            self._db.execute('UPDATE model_matches SET state=?, reviewed_at=? WHERE id=?',
                             (state, datetime.now(UTC).isoformat(), identifier))
        return self.get_match(identifier)

    def put_offering(self, offering: Offering) -> None:
        if self.get(offering.variant_id).kind != 'variant':
            raise ValueError('An offering must belong to a variant.')
        if not all((offering.id, offering.connection_id, offering.provider_model)):
            raise ValueError('An offering needs an ID, connection and provider model.')
        if self._db.execute('SELECT 1 FROM entries WHERE id=?', (offering.id,)).fetchone():
            raise ValueError('Catalog entry and offering IDs must be distinct.')
        with self._db:
            self._put_offering(offering)

    def _put_offering(self, offering: Offering) -> None:
        self._db.execute('''INSERT INTO offerings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET variant_id=excluded.variant_id,
                connection_id=excluded.connection_id, provider_model=excluded.provider_model,
                capabilities=excluded.capabilities, available=excluded.available,
                observed_at=excluded.observed_at, properties=excluded.properties,
                discovery_identity=excluded.discovery_identity''',
                         (offering.id, offering.variant_id, offering.connection_id, offering.provider_model,
                          _capabilities_json(offering.capabilities), offering.available, offering.observed_at,
                          json.dumps(dict(offering.properties), allow_nan=False), offering.discovery_identity))

    def offerings(self, connection_id: str | None = None) -> tuple[Offering, ...]:
        rows = self._db.execute('SELECT * FROM offerings WHERE (? IS NULL OR connection_id=?) ORDER BY id',
                                (connection_id, connection_id))
        return tuple(Offering(
            row['id'], row['variant_id'], row['connection_id'], row['provider_model'],
            _read_capabilities(row['capabilities']), bool(row['available']), row['observed_at'],
            {name: tuple(value) if isinstance(value, list) else value
             for name, value in json.loads(row['properties']).items()}, row['discovery_identity']) for row in rows)

    def refresh(self, connection_id: str, models: Sequence[ProviderModel]) -> tuple[Offering, ...]:
        """Commit one complete successful discovery; missing offerings become unavailable."""
        if not connection_id or len({model.id for model in models}) != len(models):
            raise ValueError('Discovery needs a connection and unique provider model IDs.')
        now = datetime.now(UTC).isoformat()
        previous = self.offerings(connection_id)
        with self._db:
            self._db.execute('UPDATE offerings SET available=0, observed_at=? WHERE connection_id=?', (now, connection_id))
            for model in models:
                if not model.id:
                    raise ValueError('A provider model ID cannot be empty.')
                identity = self.observed_identity(model)
                matching = [offering for offering in previous if offering.provider_model == model.id
                            and offering.discovery_identity in {None, identity}]
                matching.sort(key=lambda offering: (offering.available, offering.observed_at or '', offering.id), reverse=True)
                existing = matching[0] if matching else None
                if existing:
                    # Preserve explicit identity links and caller-owned properties.
                    variant_id, offering_id, properties = existing.variant_id, existing.id, existing.properties
                else:
                    canonical = model.canonical_model
                    matches = self._db.execute("SELECT id FROM entries WHERE kind='model' AND identity=?",
                                                (canonical,)).fetchall() if canonical else []
                    roots = {self.canonical_model(row['id']).id for row in matches}
                    if len(roots) > 1:
                        raise ProviderError('catalog_identity_ambiguous', 'Canonical model identity has multiple catalog records; reconcile them explicitly.')
                    if roots:
                        # Keep a unique advertised identity's original owner so revocation also covers later discovery.
                        model_id = matches[0]['id'] if len(matches) == 1 else next(iter(roots))
                    else:
                        family_id, model_id = self._new_id(), self._new_id()
                        self._put(CatalogEntry(family_id, 'family', model.family or canonical or model.id))
                        self._put(CatalogEntry(model_id, 'model', model.id, family_id, canonical))
                    variant_id, offering_id, properties = self._new_id(), self._new_id(), {}
                    self._put(CatalogEntry(variant_id, 'variant', model.variant or 'Unspecified variant', model_id,
                                           original=model.original))
                self._put_offering(Offering(offering_id, variant_id, connection_id, model.id,
                                            model.capabilities, True, now, properties, identity))
                for alias in (model.id, *model.aliases):
                    self._db.execute('''INSERT INTO aliases VALUES (?, ?, ?)
                        ON CONFLICT(namespace, value) DO UPDATE SET entry_id=excluded.entry_id''',
                                     (f'provider:{connection_id}', alias, variant_id))
        return self.offerings(connection_id)

    def resolve(self, reference: ModelReference, connections: Mapping[str, ModelConnection], *,
                operation: str, settings: Mapping[str, SettingValue] | None = None,
                features: Sequence[str] = (),
                excluded: Mapping[str, SelectionRejection] | None = None) -> ResolvedModel:
        offerings = self.offerings()
        exact = next((offering for offering in offerings if offering.id == reference.id), None)
        rejections = []
        if exact:
            variants = {exact.variant_id}
        else:
            try:
                entry = self.get(reference.id)
            except KeyError:
                raise ResolutionError(reference, (SelectionRejection(None, None, 'identity', 'Catalog ID not found.'),)) from None
            if entry.kind == 'variant':
                variants = {entry.id}
            elif entry.kind == 'model':
                root_id = self.canonical_model(entry.id).id
                originals = [variant for variant in self.entries('variant')
                             if variant.original is True and self.canonical_model(variant.parent_id).id == root_id]
                if len(originals) != 1:
                    raise ResolutionError(reference, (SelectionRejection(
                        None, None, 'variant', 'The original variant is unknown or ambiguous; select an exact variant.'),))
                variants = {originals[0].id}
            else:
                raise ResolutionError(reference, (SelectionRejection(None, None, 'identity', 'Select a model, variant or offering, not a family.'),))
        candidates = [offering for offering in offerings if offering.variant_id in variants
                      and (exact is None or offering.id == exact.id)]
        rank = {provider: index for index, provider in enumerate(reference.providers)}
        candidates.sort(key=lambda offering: (rank.get(offering.connection_id, len(rank)), offering.connection_id, offering.id))
        for offering in candidates:
            criterion, reason = '', ''
            if excluded and offering.id in excluded:
                rejections.append(excluded[offering.id])
                continue
            if reference.providers and offering.connection_id not in rank:
                criterion, reason = 'provider', 'Connection is not in the allowed provider list.'
            elif not offering.available:
                criterion, reason = 'availability', 'The last successful discovery did not contain this offering.'
            elif offering.connection_id not in connections:
                criterion, reason = 'connection', 'Connection is not configured.'
            else:
                for name, value in reference.requirements.items():
                    if value is None or offering.properties.get(name) is None or offering.properties[name] != value:
                        criterion, reason = name, 'The required offering property is unknown or does not match.'
                        break
                if not criterion:
                    try:
                        offering.capabilities.check(operation, settings or {}, features=features)
                    except ProviderError as error:
                        criterion, reason = error.code, str(error)
            if criterion:
                rejections.append(SelectionRejection(offering.id, offering.connection_id, criterion, reason))
                continue
            variant = self.get(offering.variant_id)
            return ResolvedModel(reference, self.canonical_model(variant.parent_id), variant, offering,
                                 connections[offering.connection_id], tuple(rejections))
        if not rejections:
            rejections.append(SelectionRejection(None, None, 'offering', 'No offering exists for the exact selected variant.'))
        raise ResolutionError(reference, rejections)
