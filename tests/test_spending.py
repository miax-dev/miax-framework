import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
import tempfile
import threading
import unittest

from miax.identity import IdentityRegistry
from miax.neural.budget.spending import BudgetedText, SpendingError, SpendingLedger, SpendingQuote
from miax.neural.recovery import RecoveryError, TextRecovery
from miax.neural.text.messages import Message
from miax.neural import Capabilities, CatalogEntry, ModelCatalog, ModelReference, NeuralEngine, Offering, TextGeneration
from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import Cost, ProviderReceipt, Usage


CAPABILITIES = Capabilities({'text.generate': 'supported'}, features={'streaming': 'supported'})


class SpendingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'spending.sqlite'
        self.ledger = SpendingLedger(self.path)
        self.addCleanup(self.ledger.close)
        self.catalog = ModelCatalog(':memory:')
        self.addCleanup(self.catalog.close)
        self.catalog.put(CatalogEntry('f', 'family', 'Family'))
        self.catalog.put(CatalogEntry('m', 'model', 'Model', 'f'))
        self.catalog.put(CatalogEntry('v', 'variant', 'Original', 'm', original=True))
        self.calls = []
        calls = self.calls

        class Provider:
            cost = Cost(Decimal('0.2'), 'unit')
            failure = None

            async def discover(self):
                return ()

            async def capabilities(self, model):
                return CAPABILITIES

            async def generate(self, *args, **kwargs):
                calls.append(kwargs['model'])
                yield ProviderReceipt(model=kwargs['model'], cost=self.cost, usage=Usage(input_tokens=7))
                if self.failure:
                    raise ProviderError(self.failure, 'Interrupted.')
                yield 'Answer'

        self.providers = {name: Provider() for name in ('a', 'b')}
        connections = {name: ModelConnection(name, name, 'test', provider) for name, provider in self.providers.items()}
        for name in connections:
            self.catalog.put_offering(Offering(name, 'v', name, name, CAPABILITIES))
        self.engine = NeuralEngine(connections, catalog=self.catalog)
        self.addAsyncCleanup(self.engine.aclose)
        selected = await self.engine.resolve(ModelReference('a', ('a',)))
        self.operation = TextGeneration.from_selection(selected, (Message('user', 'Hello'),))
        self.now = datetime.now(UTC)
        self.expiry = self.now + timedelta(hours=1)

    def quote(self, amount='0.8', *, operation=None, quota_ids=(), currency='unit'):
        return SpendingQuote(
            operation or self.operation, Cost(Decimal(amount) if amount is not None else None, currency),
            'https://provider.example/pricing', 'Upper bound for all charges of this captured input/output limit.',
            self.now - timedelta(seconds=1), self.expiry, quota_ids)

    def approve(self, amount='1', *, scope='task', offering='a'):
        self.ledger.approve(scope, offering, amount=Decimal(amount), currency='unit', expires_at=self.expiry)

    def receipt(self, amount, *, currency='unit'):
        return replace(self.operation.selection,
                       provider=ProviderReceipt(cost=Cost(Decimal(amount) if amount is not None else None, currency),
                                                usage=Usage(input_tokens=7)))

    async def test_parallel_reservations_cannot_overspend_shared_approval(self):
        self.approve()
        quotes = (self.quote('0.7'), self.quote('0.7'))
        barrier = threading.Barrier(2)

        def reserve(quote):
            with SpendingLedger(self.path) as ledger:
                barrier.wait(timeout=3)
                try:
                    return ledger.reserve('task', quote)
                except SpendingError as error:
                    return error.code

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(reserve, quotes))
        self.assertEqual(sum(result == 'spending_budget_exhausted' for result in results), 1)
        self.assertEqual(sum(not isinstance(result, str) for result in results), 1)
        with SpendingLedger(self.path) as reopened:
            self.assertEqual(reopened.evaluate('task', self.quote('0.4')).code, 'spending_budget_exhausted')

    async def test_unknown_accounting_holds_the_bound_until_known_cost_is_reconciled(self):
        self.approve()
        quote = self.quote()
        self.ledger.reserve('task', quote)
        unknown = self.ledger.settle(quote.id, self.receipt(None))
        self.assertEqual(unknown.state, 'unknown')
        self.assertIsNone(unknown.actual.amount)
        self.assertEqual(unknown.usage.input_tokens, 7)
        self.assertEqual(self.ledger.evaluate('task', self.quote('0.3')).code, 'spending_budget_exhausted')
        settled = self.ledger.settle(quote.id, self.receipt('0.2'))
        self.assertEqual(settled.actual.amount, Decimal('0.2'))
        self.assertTrue(self.ledger.evaluate('task', self.quote('0.7')).allowed)
        self.assertEqual(self.ledger.settle(quote.id, self.receipt('0.2')), settled)
        self.assertEqual(self.ledger.evaluate('task', quote).code, 'reservation_exists')

    async def test_approval_is_targeted_revocable_and_never_resets_existing_obligations(self):
        quote = self.quote()
        self.assertEqual(self.ledger.evaluate('task', quote).code, 'spending_approval_required')
        self.approve()
        self.ledger.reserve('task', quote)
        self.ledger.revoke('task', 'a')
        self.assertEqual(self.ledger.evaluate('task', self.quote('0.1')).code, 'spending_approval_required')
        self.approve()
        self.assertEqual(self.ledger.evaluate('task', self.quote('0.3')).code, 'spending_budget_exhausted')
        self.assertEqual(self.ledger.evaluate('other-task', self.quote('0.1')).code, 'spending_approval_required')
        self.assertEqual(self.ledger.evaluate('task', self.quote('0.1', currency='other-unit')).code,
                         'spending_currency_mismatch')
        self.approve(scope='precision')
        self.ledger.reserve('precision', self.quote('1'))
        self.assertEqual(self.ledger.evaluate('precision', self.quote('1e-40')).code, 'spending_budget_exhausted')

    async def test_zero_cost_needs_current_evidence_and_declared_quotas_are_atomic(self):
        self.assertEqual(self.ledger.evaluate('task', self.quote(None)).code, 'price_unknown')
        expired = replace(self.quote('0'), observed_at=self.now - timedelta(hours=2),
                          expires_at=self.now - timedelta(hours=1))
        self.assertEqual(self.ledger.evaluate('task', expired).code, 'price_stale')
        first = self.quote('0', quota_ids=('account:daily', 'account:minute'))
        self.assertEqual(self.ledger.evaluate('task', first).code, 'quota_unknown')
        for identifier in ('account:daily', 'account:minute'):
            self.ledger.set_quota(identifier, remaining=1, source='provider quota report',
                                  observed_at=self.now, expires_at=self.expiry)
        self.ledger.reserve('task', first)
        self.assertEqual(self.ledger.evaluate('task', self.quote('0', quota_ids=('account:daily',))).code,
                         'quota_exhausted')
        for identifier, remaining in (('other:daily', 1), ('other:minute', 0)):
            self.ledger.set_quota(identifier, remaining=remaining, source='provider quota report',
                                  observed_at=self.now, expires_at=self.expiry)
        with self.assertRaises(SpendingError):
            self.ledger.reserve('task', self.quote('0', quota_ids=('other:daily', 'other:minute')))
        self.assertTrue(self.ledger.evaluate('task', self.quote('0', quota_ids=('other:daily',))).allowed)
        self.ledger.set_quota('account:daily', remaining=999, source='provider quota report',
                              observed_at=datetime.now(UTC), expires_at=self.expiry)
        self.assertEqual(self.ledger.evaluate('task', self.quote('0', quota_ids=('account:daily',))).code,
                         'quota_exhausted')

    async def test_overrun_records_actual_cost_blocks_further_calls_and_requires_review(self):
        self.approve()
        quote = self.quote('0.3')
        self.ledger.reserve('task', quote)
        with self.assertRaises(SpendingError) as caught:
            self.ledger.settle(quote.id, self.receipt('0.7'))
        self.assertEqual(caught.exception.code, 'spending_overrun')
        recorded = self.ledger.get(quote.id)
        self.assertEqual((recorded.state, recorded.actual.amount), ('overrun', Decimal('0.7')))
        self.assertEqual(self.ledger.evaluate('task', self.quote('0')).code, 'spending_overrun')
        self.ledger.review_overrun(quote.id)
        self.assertEqual(self.ledger.evaluate('task', self.quote('0.4')).code, 'spending_budget_exhausted')
        self.assertTrue(self.ledger.evaluate('task', self.quote('0.2')).allowed)

    async def test_budgeted_request_keeps_normal_handles_and_never_reports_an_overrun_as_success(self):
        denied = self.engine.infer(BudgetedText(self.ledger, 'task', self.quote()))
        with self.assertRaises(ProviderError) as caught:
            await denied.result()
        self.assertEqual(caught.exception.code, 'spending_approval_required')
        self.assertEqual(self.calls, [])
        self.approve()
        quote = self.quote('0.1')
        request = self.engine.infer(BudgetedText(self.ledger, 'task', quote))
        with self.assertRaises(ProviderError) as caught:
            await request.result()
        self.assertEqual(caught.exception.code, 'spending_overrun')
        self.assertEqual(request.snapshot.output.content, 'Answer')
        self.assertEqual(request.snapshot.receipt.inference.provider.cost.amount, Decimal('0.2'))
        self.assertEqual(self.ledger.get(quote.id).actual.amount, Decimal('0.2'))

    async def test_recovery_authorizes_each_attempt_and_never_uses_an_unapproved_paid_target(self):
        self.approve()
        self.providers['a'].failure = 'provider_timeout'
        quotes = []

        def authorize(operation):
            quote = self.quote('0.3', operation=operation)
            quotes.append(quote)
            return BudgetedText(self.ledger, 'task', quote)

        with self.assertRaises(RecoveryError) as caught:
            async with aclosing(TextRecovery(max_attempts=2).run(
                self.engine, ModelReference('v', ('a', 'b')), (), authorize=authorize,
            )) as events:
                async for _ in events:
                    pass
        self.assertEqual(caught.exception.code, 'spending_approval_required')
        self.assertEqual(self.calls, ['a'])
        self.assertEqual(self.ledger.get(quotes[0].id).actual.amount, Decimal('0.2'))

        self.calls.clear()

        def changed_input(operation):
            return BudgetedText(self.ledger, 'task', self.quote(
                '0.3', operation=replace(operation, messages=(Message('user', 'Different input'),))))

        with self.assertRaises(ProviderError) as changed:
            async with aclosing(TextRecovery(max_attempts=2).run(
                self.engine, ModelReference('v', ('a', 'b')), (), authorize=changed_input,
            )) as events:
                async for _ in events:
                    pass
        self.assertEqual(changed.exception.code, 'authorization_target_mismatch')
        self.assertEqual(self.calls, [])

    async def test_cancellation_keeps_unknown_charges_reserved_instead_of_assuming_a_refund(self):
        started, closed = asyncio.Event(), asyncio.Event()

        class WaitingProvider:
            async def discover(self):
                return ()

            async def capabilities(self, model):
                return CAPABILITIES

            async def generate(self, *args, **kwargs):
                yield ProviderReceipt()
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()

        self.engine.connections['a'] = ModelConnection('a', 'a', 'test', WaitingProvider())
        selected = await self.engine.resolve(ModelReference('a', ('a',)))
        quote = self.quote(operation=TextGeneration.from_selection(selected, ()))
        self.approve()
        request = self.engine.infer(BudgetedText(self.ledger, 'task', quote))
        await started.wait()
        await request.aclose()
        self.assertTrue(closed.is_set())
        self.assertEqual(request.snapshot.status, 'cancelled')
        self.assertEqual(self.ledger.get(quote.id).state, 'unknown')
        self.assertIsNone(self.ledger.get(quote.id).actual.amount)
        self.assertEqual(self.ledger.evaluate('task', self.quote('0.3')).code, 'spending_budget_exhausted')

    async def test_grant_identity_resolves_after_the_ledger_reopens(self):
        registry_path = Path(self.directory.name) / 'identities.sqlite'
        ledger_path = Path(self.directory.name) / 'grant-ledger.sqlite'
        with IdentityRegistry(registry_path) as identities:
            with SpendingLedger(ledger_path, identities) as ledger:
                grant = identities.issue('miax.neural.grant/1', issuer=identities.root)
                quote = replace(self.quote(), id=str(grant))
                ledger.approve('task', 'a', amount=Decimal('1'), currency='unit', expires_at=self.expiry)
                reserved = ledger.reserve('task', quote)
                self.assertEqual(reserved.id, str(grant))
                self.assertEqual(identities.resolve(reserved.id).type_id, 'miax.neural.grant/1')
                plain = self.quote()
                decision = ledger.evaluate('task', plain)
                self.assertEqual(decision.code, 'invalid_identity')
        with IdentityRegistry(registry_path) as identities:
            with SpendingLedger(ledger_path, identities) as ledger:
                self.assertEqual(ledger.get(str(grant)).state, 'reserved')
                self.assertEqual(identities.resolve(str(grant)).state, 'active')
