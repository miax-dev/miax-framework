import unittest

from miax.neural.choice import ModelChoice
from miax.neural.errors import ProviderError
from miax.neural.knowledge import ModelEstimate
from miax.neural.selection import Candidate, ModelRequirement, ModelSelector


class ModelSelectionTests(unittest.TestCase):
    def setUp(self):
        self.selector = ModelSelector()
        self.fast = Candidate(ModelChoice('one', 'fast'), 'free', frozenset({'tools'}),
                              available=True, data_allowed=True, estimate=ModelEstimate(.4, .2, ()))
        self.strong = Candidate(ModelChoice('two', 'strong'), 'free', frozenset({'tools'}),
                                available=True, data_allowed=True, estimate=ModelEstimate(.9, .2, ()))

    def test_quality_stickiness_and_exhaustion(self):
        req = ModelRequirement('reply', 'coding', frozenset({'tools'}))
        chosen = self.selector.select(req, (self.fast, self.strong))
        self.assertEqual(chosen.candidate, self.strong)
        self.assertEqual(self.selector.select(req, (self.fast, self.strong), sticky=self.fast.choice).candidate,
                         self.fast)
        unavailable = Candidate(self.fast.choice, 'free', self.fast.features,
                                available=True, data_allowed=True, quota_remaining=0)
        switched = self.selector.select(req, (unavailable, self.strong), sticky=self.fast.choice)
        self.assertTrue(switched.switched)

    def test_exact_choice_does_not_override_cost_or_fall_back(self):
        paid = Candidate(ModelChoice('one', 'paid'), 'unknown', frozenset(), available=True, data_allowed=True)
        with self.assertRaises(ProviderError):
            self.selector.select(ModelRequirement('reply', 'chat', exact=paid.choice), (paid, self.fast))
        chosen = self.selector.select(ModelRequirement('reply', 'chat', exact=paid.choice, paid_approved=True),
                                      (paid, self.fast))
        self.assertTrue(chosen.pinned)
        self.assertEqual(chosen.alternatives, ())

    def test_unknown_evidence_and_reserve_are_not_guessed(self):
        router = Candidate(ModelChoice('one', 'router'), 'free', frozenset(),
                           available=True, data_allowed=True, free_router=True)
        unknown = Candidate(ModelChoice('one', 'other'), 'free', frozenset(), available=True, data_allowed=True)
        result = self.selector.select(ModelRequirement('reply', 'chat'), (unknown, router))
        self.assertEqual(result.candidate, router)
        self.assertTrue(result.provisional)
        facts = Candidate(ModelChoice('one', 'facts'), 'free', frozenset(), available=True, data_allowed=True,
                          prior=.4)
        result = self.selector.select(ModelRequirement('reply', 'chat'), (router, facts, unknown))
        self.assertEqual((result.candidate, result.reason), (facts, 'provisional choice from quick model facts'))
        self.assertTrue(result.provisional)
        with self.assertRaises(ValueError):
            Candidate(ModelChoice('one', 'x'), 'free', frozenset(), prior=1.5)
        with self.assertRaises(ProviderError):
            self.selector.select(ModelRequirement('reply', 'chat', minimum_strength=.7), (router,))
        limited = Candidate(self.fast.choice, 'free', frozenset(), available=True, data_allowed=True, quota_remaining=2)
        with self.assertRaises(ProviderError):
            self.selector.select(ModelRequirement('research', 'chat', quota_reserve=2), (limited,))

    def test_invalid_approval_and_unsourced_router_are_rejected(self):
        with self.assertRaises(ValueError):
            ModelRequirement('reply', 'chat', paid_approved='yes')
        with self.assertRaises(ValueError):
            Candidate(ModelChoice('one', 'router'), 'unknown', frozenset(), free_router=True)

    def test_speed_only_breaks_near_ties(self):
        slow = Candidate(self.strong.choice, 'free', frozenset(), available=True, data_allowed=True,
                         estimate=ModelEstimate(.8, .1, ()), speed=ModelEstimate(0, .1, ()))
        quick = Candidate(self.fast.choice, 'free', frozenset(), available=True, data_allowed=True,
                          estimate=ModelEstimate(.79, .1, ()), speed=ModelEstimate(1, .1, ()))
        self.assertEqual(self.selector.select(ModelRequirement('reply', 'chat'), (slow, quick)).candidate, quick)
        weaker = Candidate(self.fast.choice, 'free', frozenset(), available=True, data_allowed=True,
                           estimate=ModelEstimate(.7, .1, ()), speed=ModelEstimate(1, .1, ()))
        self.assertEqual(self.selector.select(ModelRequirement('reply', 'chat'), (slow, weaker)).candidate, slow)

    def test_reliability_breaks_close_quality_ties_without_overriding_clear_quality(self):
        strong = Candidate(self.strong.choice, 'free', self.strong.features, available=True, data_allowed=True,
                           estimate=ModelEstimate(.9, .2, ()), reliability=ModelEstimate(0, .1, ()))
        close = Candidate(self.fast.choice, 'free', self.fast.features, available=True, data_allowed=True,
                          estimate=ModelEstimate(.88, .2, ()), reliability=ModelEstimate(1, .1, ()))
        result = self.selector.select(ModelRequirement('reply', 'coding'), (strong, close))
        self.assertEqual(result.candidate, close)
        weak = Candidate(self.fast.choice, 'free', self.fast.features, available=True, data_allowed=True,
                         estimate=ModelEstimate(.4, .2, ()), reliability=ModelEstimate(1, .1, ()))
        self.assertEqual(self.selector.select(ModelRequirement('reply', 'coding'), (strong, weak)).candidate, strong)
