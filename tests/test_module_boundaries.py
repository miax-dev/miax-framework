"""Canonical ownership and compatibility with existing framework consumers."""

import subprocess
import sys
import unittest

from miax.conversation import ConversationRunner
from miax.http_status import error_status
from miax.messages import Message
from miax.models import ModelInfo
from miax.providers.base import ChatProvider, ModelConnection
from miax.providers.errors import ProviderError
from miax.providers.ollama import OllamaProvider
from miax.providers.openai_compatible import OpenAICompatibleProvider


class ModuleBoundaryTests(unittest.TestCase):
    def test_legacy_imports_are_the_same_contracts(self):
        from miax import conversation
        from miax.compatible_api import CompatibleAPIProvider
        from miax.ollama import OllamaProvider as LegacyOllamaProvider

        for legacy, canonical in [
            (conversation.Assistant, ConversationRunner),
            (conversation.Message, Message),
            (conversation.ModelInfo, ModelInfo),
            (conversation.ModelProvider, ChatProvider),
            (conversation.ModelConnection, ModelConnection),
            (conversation.ModelError, ProviderError),
            (CompatibleAPIProvider, OpenAICompatibleProvider),
            (LegacyOllamaProvider, OllamaProvider),
        ]:
            self.assertIs(legacy, canonical)

    def test_core_imports_do_not_load_http_or_provider_implementations(self):
        subprocess.run([sys.executable, '-c', '''
import sys
from miax.conversation import ConversationRunner
from miax.messages import Message
from miax.models import ModelInfo
from miax.providers.base import ChatProvider, ModelConnection
from miax.providers.errors import ProviderError
assert not any(name in sys.modules for name in ('fastapi', 'httpx', 'miax.http_api', 'miax.http_status'))
'''], check=True)

    def test_http_mapping_and_legacy_explicit_status(self):
        from miax.conversation import ModelError

        for code, status in [('connection_not_available', 409), ('model_not_available', 409),
                             ('model_not_supported', 409), ('provider_timeout', 504),
                             ('provider_unavailable', 503), ('provider_busy', 503),
                             ('provider_auth', 401), ('provider_limit', 429),
                             ('invalid_response', 502), ('unknown_failure', 502)]:
            with self.subTest(code=code):
                error = ProviderError(code, 'Safe failure')
                self.assertEqual(error_status(error), status)
                self.assertEqual(error.status, status)
        legacy = ModelError('application_failure', 'Safe application error', 422)
        self.assertEqual(error_status(legacy), 422)
        self.assertEqual(legacy.status, 422)
