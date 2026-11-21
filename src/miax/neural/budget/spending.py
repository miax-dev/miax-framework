"""Caller-owned spending grants, conservative reservations and quoted inference."""

from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import sqlite3
from typing import Literal
from uuid import uuid4

from miax.identity import Identity, IdentityError, IdentityRegistry
from miax.neural.text.messages import Message, ToolCall
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import Cost, InferenceReceipt, Usage
from miax.neural.request import ReceiptUpdate
from miax.neural.text.generation import TextGeneration


def _time(value: datetime) -> str:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError('Spending metadata requires timezone-aware timestamps.')
    return value.astimezone(UTC).isoformat()


GRANT_TYPE = 'miax.neural.grant/1'


def _cost(cost: Cost) -> None:
    if cost.amount is not None and (
        not isinstance(cost.amount, Decimal) or not cost.amount.is_finite() or cost.amount < 0
    ):
        raise ValueError('Cost must be an unknown or finite nonnegative Decimal.')
    if cost.currency is not None and (not isinstance(cost.currency, str) or not cost.currency.strip()):
        raise ValueError('Cost currency/unit must be a nonempty string when known.')


@dataclass(frozen=True)
class SpendingQuote:
    operation: TextGeneration
    upper_bound: Cost
    source: str
    basis: str
    observed_at: datetime
    expires_at: datetime
    quota_ids: tuple[str, ...] = ()
    id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self):
        identifier = str(self.id) if isinstance(self.id, Identity) else self.id
        if not isinstance(identifier, str) or not identifier:
            raise ValueError('A spending quote needs an identifier.')
        object.__setattr__(self, 'id', identifier)
        operation = replace(self.operation)
        selection = operation.selection
        if (selection is None or selection.offering_id is None or selection.variant_id is None
                or selection.connection_id != operation.connection.id or selection.requested_model != operation.model):
            raise ValueError('A spending quote requires a captured, catalog-selected text operation.')
        if not isinstance(self.source, str) or not self.source.strip() or not isinstance(self.basis, str) or not self.basis.strip():
            raise ValueError('A spending quote needs a source and the basis for its per-request upper bound.')
        _cost(self.upper_bound)
        if _time(self.observed_at) >= _time(self.expires_at):
            raise ValueError('A quote must expire after its observation.')
        if any(not isinstance(identifier, str) or not identifier for identifier in self.quota_ids):
            raise ValueError('Quota identifiers must be nonempty strings.')
        object.__setattr__(self, 'operation', operation)
        object.__setattr__(self, 'quota_ids', tuple(dict.fromkeys(self.quota_ids)))

    @property
    def offering_id(self) -> str:
        selection = self.operation.selection
        if selection is None or selection.offering_id is None:
            raise ValueError('The quote has no selected offering.')
        return selection.offering_id


@dataclass(frozen=True)
class SpendingDecision:
    allowed: bool
    code: str
    reason: str


@dataclass(frozen=True)
class BudgetReservation:
    id: str
    scope_id: str
    offering_id: str
    state: Literal['reserved', 'unknown', 'settled', 'overrun']
    reserved: Cost
    actual: Cost
    usage: Usage
    source: str
    basis: str
    reserved_at: datetime


class SpendingError(ProviderError):
    pass


class SpendingLedger:
    """One explicit private SQLite store; never share budget state via catalog sync."""

    def __init__(self, path: str | Path, identities: IdentityRegistry | None = None):
        if identities is not None and identities.path is None:
            raise ValueError('Grant identities require a saved registry.')
        self.identities = identities
        self._db = sqlite3.connect(str(path))
        self._db.row_factory = sqlite3.Row
        application = self._db.execute('PRAGMA application_id').fetchone()[0]
        version = self._db.execute('PRAGMA user_version').fetchone()[0]
        existing = self._db.execute("SELECT 1 FROM sqlite_master WHERE type='table'").fetchone()
        if (application not in {0, 1296646483} or version not in {0, 1}
                or (application == 0 and existing is not None)):
            self._db.close()
            raise ValueError('This is not a supported MIAX spending ledger.')
        self._db.executescript('''
            CREATE TABLE IF NOT EXISTS grants (
                scope_id TEXT NOT NULL, offering_id TEXT NOT NULL,
                amount TEXT NOT NULL, currency TEXT NOT NULL, expires_at TEXT NOT NULL,
                revoked INTEGER NOT NULL, PRIMARY KEY(scope_id,offering_id)
            );
            CREATE TABLE IF NOT EXISTS quotas (
                id TEXT PRIMARY KEY, remaining INTEGER NOT NULL, expires_at TEXT NOT NULL,
                source TEXT NOT NULL, observed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reservations (
                id TEXT PRIMARY KEY, scope_id TEXT NOT NULL, offering_id TEXT NOT NULL,
                amount TEXT NOT NULL, currency TEXT NOT NULL, state TEXT NOT NULL,
                quote TEXT NOT NULL, accounting TEXT, charged TEXT
            );
            PRAGMA application_id=1296646483;
            PRAGMA user_version=1;
        ''')
        if identities is not None:
            try:
                identities.register_type(GRANT_TYPE, authority=identities.root, can_issue=False, durable=True)
            except Exception:
                self._db.close()
                raise

    def close(self) -> None:
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def approve(self, scope_id: str, offering_id: str, *, amount: Decimal,
                currency: str, expires_at: datetime) -> None:
        """The host calls only after approval; changing a cap never resets prior charges."""
        _cost(Cost(amount, currency))
        if (not isinstance(scope_id, str) or not scope_id or not isinstance(offering_id, str) or not offering_id
                or amount is None or currency is None or amount <= 0
                or _time(expires_at) <= _time(datetime.now(UTC))):
            raise ValueError('Approval needs a scope, offering, positive budget and future expiry.')
        with self._db:
            self._db.execute('BEGIN IMMEDIATE')
            old = self._db.execute('SELECT currency FROM grants WHERE scope_id=? AND offering_id=?',
                                   (scope_id, offering_id)).fetchone()
            if old is not None and old['currency'] != currency:
                raise SpendingError('spending_currency_mismatch', 'A scoped grant cannot change currency/unit.')
            self._db.execute('''INSERT INTO grants VALUES (?,?,?,?,?,0)
                ON CONFLICT(scope_id,offering_id) DO UPDATE SET amount=excluded.amount,
                    expires_at=excluded.expires_at, revoked=0''',
                             (scope_id, offering_id, str(amount), currency, _time(expires_at)))

    def revoke(self, scope_id: str, offering_id: str) -> None:
        with self._db:
            changed = self._db.execute('UPDATE grants SET revoked=1 WHERE scope_id=? AND offering_id=?',
                                       (scope_id, offering_id)).rowcount
            if not changed:
                raise KeyError((scope_id, offering_id))

    def set_quota(self, identifier: str, *, remaining: int, source: str,
                  observed_at: datetime, expires_at: datetime) -> None:
        """Use a reported remaining request allowance, not a guessed service limit."""
        now = _time(datetime.now(UTC))
        observed, expiry = _time(observed_at), _time(expires_at)
        if (not isinstance(identifier, str) or not identifier or type(remaining) is not int or remaining < 0
                or not isinstance(source, str) or not source.strip()
                or not observed <= now < expiry):
            raise ValueError('A quota needs a sourced, current remaining-request observation.')
        with self._db:
            self._db.execute('BEGIN IMMEDIATE')
            old = self._db.execute('SELECT * FROM quotas WHERE id=?', (identifier,)).fetchone()
            if old is not None and old['expires_at'] > now:
                if expiry != old['expires_at'] or observed < old['observed_at']:
                    raise SpendingError('quota_conflict', 'An active quota window cannot be reset or replaced by older metadata.')
                # A refresh cannot refund locally admitted requests whose upstream accounting may lag.
                remaining = min(remaining, old['remaining'])
            elif old is not None and observed < old['expires_at']:
                raise SpendingError('quota_conflict', 'A new quota window needs a new remaining-allowance observation.')
            self._db.execute('''INSERT INTO quotas VALUES (?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET remaining=excluded.remaining, expires_at=excluded.expires_at,
                    source=excluded.source, observed_at=excluded.observed_at''',
                             (identifier, remaining, expiry, source, observed))

    def _check(self, scope_id: str, quote: SpendingQuote) -> None:
        if self.identities is not None:
            try:
                record = self.identities.resolve(quote.id)
            except IdentityError as error:
                raise SpendingError('invalid_identity', 'A reservation needs an active grant identity.') from error
            if record.type_id != GRANT_TYPE or record.state != 'active':
                raise SpendingError('invalid_identity', 'A reservation needs an active grant identity.')
        if not isinstance(scope_id, str) or not scope_id:
            raise ValueError('A spending scope must be a nonempty string.')
        now = _time(datetime.now(UTC))
        if not _time(quote.observed_at) <= now < _time(quote.expires_at):
            raise SpendingError('price_stale', 'The request quote is expired or not yet valid.')
        amount, currency = quote.upper_bound.amount, quote.upper_bound.currency
        if amount is None or currency is None:
            raise SpendingError('price_unknown', 'Unknown request cost is not evidence that inference is free.')
        if self._db.execute('SELECT 1 FROM reservations WHERE id=?', (quote.id,)).fetchone():
            raise SpendingError('reservation_exists', 'This quote already authorized an attempt; reconcile it instead of submitting again.')
        rows = self._db.execute('SELECT * FROM reservations WHERE scope_id=? AND offering_id=?',
                                (scope_id, quote.offering_id)).fetchall()
        if any(row['state'] == 'overrun' for row in rows):
            raise SpendingError('spending_overrun', 'A prior quote was violated; this scoped offering needs review.')
        if amount > 0:
            grant = self._db.execute('SELECT * FROM grants WHERE scope_id=? AND offering_id=?',
                                     (scope_id, quote.offering_id)).fetchone()
            if grant is None or grant['revoked'] or grant['expires_at'] <= now:
                raise SpendingError('spending_approval_required', 'A current scoped approval is required for this paid offering.')
            if grant['currency'] != currency:
                raise SpendingError('spending_currency_mismatch', 'Quote and approved budget have different currencies/units.')
            if any(row['currency'] != currency for row in rows):
                raise SpendingError('spending_currency_mismatch', 'Prior reservations use a different currency/unit.')
            committed = sum((Fraction(Decimal(row['charged'] if row['charged'] is not None else row['amount']))
                             for row in rows), Fraction(0))
            if committed + Fraction(amount) > Fraction(Decimal(grant['amount'])):
                raise SpendingError('spending_budget_exhausted', 'This request exceeds the remaining approved budget.')
        for identifier in quote.quota_ids:
            quota = self._db.execute('SELECT * FROM quotas WHERE id=?', (identifier,)).fetchone()
            if quota is None or quota['expires_at'] <= now:
                raise SpendingError('quota_unknown', 'A required request quota is missing or expired.')
            if quota['remaining'] <= 0:
                raise SpendingError('quota_exhausted', 'A required request quota is exhausted.')

    def evaluate(self, scope_id: str, quote: SpendingQuote) -> SpendingDecision:
        """Preview only; reserve checks again under a write lock."""
        try:
            self._check(scope_id, quote)
        except SpendingError as error:
            return SpendingDecision(False, error.code, str(error))
        return SpendingDecision(True, 'allowed', 'Known zero upper bound or sufficient scoped approval and declared quotas.')

    def reserve(self, scope_id: str, quote: SpendingQuote) -> BudgetReservation:
        metadata = {'source': quote.source, 'basis': quote.basis, 'observed_at': _time(quote.observed_at),
                    'expires_at': _time(quote.expires_at), 'quota_ids': quote.quota_ids}
        with self._db:
            self._db.execute('BEGIN IMMEDIATE')
            self._check(scope_id, quote)
            metadata['reserved_at'] = _time(datetime.now(UTC))
            self._db.execute('INSERT INTO reservations VALUES (?,?,?,?,?,?,?,?,?)',
                             (quote.id, scope_id, quote.offering_id, str(quote.upper_bound.amount),
                              quote.upper_bound.currency, 'reserved', json.dumps(metadata), None, None))
            for identifier in quote.quota_ids:
                self._db.execute('UPDATE quotas SET remaining=remaining-1 WHERE id=?', (identifier,))
        return self.get(quote.id)

    def get(self, identifier: str) -> BudgetReservation:
        row = self._db.execute('SELECT * FROM reservations WHERE id=?', (identifier,)).fetchone()
        if row is None:
            raise KeyError(identifier)
        quote, accounting = json.loads(row['quote']), json.loads(row['accounting']) if row['accounting'] is not None else None
        actual = accounting['cost'] if accounting is not None else {'amount': None, 'currency': None}
        return BudgetReservation(
            row['id'], row['scope_id'], row['offering_id'], row['state'], Cost(Decimal(row['amount']), row['currency']),
            Cost(Decimal(actual['amount']) if actual['amount'] is not None else None, actual['currency']),
            Usage(**accounting['usage']) if accounting is not None else Usage(), quote['source'], quote['basis'],
            datetime.fromisoformat(quote['reserved_at']))

    def reservations(self, scope_id: str) -> tuple[BudgetReservation, ...]:
        return tuple(self.get(row['id']) for row in self._db.execute(
            'SELECT id FROM reservations WHERE scope_id=? ORDER BY rowid', (scope_id,)))

    def settle(self, identifier: str, receipt: InferenceReceipt | None) -> BudgetReservation:
        cost = receipt.provider.cost if receipt is not None else Cost()
        _cost(cost)
        usage = receipt.provider.usage if receipt is not None else Usage()
        accounting = json.dumps({
            'cost': {'amount': str(cost.amount) if cost.amount is not None else None, 'currency': cost.currency},
            'usage': asdict(usage), 'provider_request_id': receipt.provider.request_id if receipt is not None else None,
            'reported_model': receipt.provider.model if receipt is not None else None,
        }, sort_keys=True)
        problem = None
        with self._db:
            self._db.execute('BEGIN IMMEDIATE')
            row = self._db.execute('SELECT * FROM reservations WHERE id=?', (identifier,)).fetchone()
            if row is None:
                raise KeyError(identifier)
            if receipt is not None and receipt.offering_id != row['offering_id']:
                raise SpendingError('spending_target_mismatch', 'The receipt belongs to a different offering.')
            if row['state'] not in {'reserved', 'unknown'}:
                if row['accounting'] == accounting:
                    if row['state'] == 'overrun':
                        raise SpendingError('spending_overrun', 'This reservation already records a quote violation.')
                    return self.get(identifier)
                raise SpendingError('reservation_settled', 'Known terminal accounting cannot be overwritten.')
            state, charged = 'unknown', None
            if cost.amount is not None and cost.currency is not None:
                if cost.currency != row['currency']:
                    state, problem = 'overrun', 'spending_currency_mismatch'
                else:
                    state, charged = 'settled', str(cost.amount)
                    if cost.amount > Decimal(row['amount']):
                        state, problem = 'overrun', 'spending_overrun'
            self._db.execute('UPDATE reservations SET state=?, accounting=?, charged=? WHERE id=?',
                             (state, accounting, charged, identifier))
        if problem is not None:
            raise SpendingError(problem, 'Provider accounting violated the quote; recorded actual evidence and blocked further scoped attempts.')
        return self.get(identifier)

    def review_overrun(self, identifier: str) -> BudgetReservation:
        """Acknowledge known same-unit accounting without refunding or increasing approval."""
        with self._db:
            self._db.execute('BEGIN IMMEDIATE')
            reservation = self.get(identifier)
            if (reservation.state != 'overrun' or reservation.actual.currency != reservation.reserved.currency
                    or reservation.actual.amount is None):
                raise SpendingError('spending_review_required', 'Only a known same-unit overrun can be acknowledged.')
            self._db.execute("UPDATE reservations SET state='settled' WHERE id=?", (identifier,))
        return self.get(identifier)


@dataclass(frozen=True)
class BudgetedText:
    ledger: SpendingLedger
    scope_id: str
    quote: SpendingQuote

    @property
    def operation(self) -> TextGeneration:
        return self.quote.operation

    def initial_output(self) -> Message:
        return self.quote.operation.initial_output()

    def accumulate(self, output: Message, delta: str | ToolCall) -> Message:
        return self.quote.operation.accumulate(output, delta)

    async def run(self) -> AsyncGenerator[str | ToolCall | ReceiptUpdate, None]:
        self.ledger.reserve(self.scope_id, self.quote)
        latest = None
        try:
            async with aclosing(self.quote.operation.run()) as events:
                async for event in events:
                    if isinstance(event, ReceiptUpdate):
                        latest = event.receipt
                    yield event
        finally:
            self.ledger.settle(self.quote.id, latest)
