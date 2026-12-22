import unittest

from miax.tools.approval import ApprovalError, ApprovalLedger


class ApprovalLedgerTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.ledger = ApprovalLedger(clock=lambda: self.now, capacity=2)
        self.action = {"kind": "load", "module": "studio", "fingerprint": "original"}

    def test_request_is_a_snapshot_not_a_mutable_permission(self):
        request = self.ledger.propose(self.action, ttl=60)
        self.action["fingerprint"] = "modified"
        with self.assertRaises(ApprovalError) as error:
            self.ledger.decide(request.id, self.action, approve=True)
        self.assertEqual(error.exception.code, "approval_changed")
        snapshot = request.action
        snapshot["fingerprint"] = "modified"
        self.assertEqual(request.action["fingerprint"], "original")

    def test_only_approved_exact_actions_can_be_consumed_once(self):
        request = self.ledger.propose(self.action, ttl=60)
        with self.assertRaises(ApprovalError):
            self.ledger.consume(request.id, self.action)
        self.ledger.decide(request.id, self.action, approve=True)
        self.ledger.consume(request.id, self.action)
        with self.assertRaises(ApprovalError):
            self.ledger.consume(request.id, self.action)

    def test_decline_and_expiration_fail_closed(self):
        request = self.ledger.propose(self.action, ttl=60)
        self.ledger.decide(request.id, self.action, approve=False)
        with self.assertRaises(ApprovalError):
            self.ledger.consume(request.id, self.action)
        with self.assertRaises(ApprovalError):
            self.ledger.decide(request.id, self.action, approve=True)
        second = self.ledger.propose(self.action, ttl=60)
        self.ledger.decide(second.id, self.action, approve=True)
        self.now += 60
        with self.assertRaises(ApprovalError) as error:
            self.ledger.consume(second.id, self.action)
        self.assertEqual(error.exception.code, "approval_expired")

    def test_modified_action_burns_grant_and_restart_cannot_restore_it(self):
        request = self.ledger.propose(self.action, ttl=60)
        self.ledger.decide(request.id, self.action, approve=True)
        with self.assertRaises(ApprovalError):
            self.ledger.consume(request.id, {**self.action, "fingerprint": "changed"})
        with self.assertRaises(ApprovalError):
            self.ledger.consume(request.id, self.action)
        with self.assertRaises(ApprovalError):
            ApprovalLedger().consume(request.id, self.action)

    def test_capacity_and_expiration_are_bounded(self):
        for _ in range(2):
            self.ledger.propose(self.action, ttl=1)
        with self.assertRaises(ApprovalError):
            self.ledger.propose(self.action, ttl=1)
        self.now += 1
        self.ledger.propose(self.action, ttl=1)
        for invalid in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(ttl=invalid), self.assertRaises(ValueError):
                self.ledger.propose(self.action, ttl=invalid)
