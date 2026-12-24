import unittest

import httpx

from miax.neural.providers.openai_compatible import OpenAICompatibleProvider
from miax.neural.quota import QuotaTracker
from miax.neural.text.messages import Message


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class QuotaTrackerTests(unittest.TestCase):
    def test_reports_counts_resets_and_cooldowns(self):
        clock = Clock()
        quota = QuotaTracker(clock=clock)
        self.assertIsNone(quota.remaining('groq'))
        self.assertTrue(quota.observe_headers('groq', {
            'X-RateLimit-Remaining-Requests': '9', 'x-ratelimit-reset-requests': '2m30s',
            'x-ratelimit-remaining-requests-day': '400'}))
        self.assertEqual(quota.remaining('groq'), 9)
        quota.used('groq')
        self.assertEqual(quota.remaining('groq'), 8)
        clock.now += 151
        self.assertIsNone(quota.remaining('groq'))
        quota.report('router', 3)
        quota.limited('router', retry_after=30)
        self.assertEqual(quota.remaining('router'), 0)
        self.assertFalse(quota.available('router'))
        clock.now += 31
        self.assertTrue(quota.available('router'))
        self.assertFalse(quota.observe_headers('other', {'x-ratelimit-remaining-requests': 'many'}))
        with self.assertRaises(ValueError):
            quota.report('router', -1)


class ProviderObserverTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_response_headers_are_observed(self):
        seen = []

        async def handler(request):
            return httpx.Response(200, headers={'x-ratelimit-remaining-requests': '4'}, json={
                'choices': [{'message': {'role': 'assistant', 'content': 'ok'}, 'finish_reason': 'stop'}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatibleProvider(client, 'https://example.test/v1', ('m',),
                                                response_observer=lambda headers, status: seen.append((headers, status)))
            events = [event async for event in provider.generate([Message('user', 'Hi')], model='m',
                                                                 settings={}, stream=False)]
        self.assertIn('ok', events)
        self.assertEqual((seen[0][0]['x-ratelimit-remaining-requests'], seen[0][1]), ('4', 200))
