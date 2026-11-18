"""Core dependency boundaries and transport-specific error mapping."""

import subprocess
import sys
import unittest
from pathlib import Path

from miax.http_status import error_status
from miax.providers.errors import ProviderError


class ModuleBoundaryTests(unittest.TestCase):
    def test_core_imports_do_not_load_http_or_provider_implementations(self):
        subprocess.run([sys.executable, '-I', '-S', '-c', '''
import asyncio
import sys
sys.path.insert(0, sys.argv[1])
from miax.assistant import AssistantRuntime
from miax.conversation import ConversationRunner
from miax.core import Core
from miax.messages import Message
from miax.models import ModelInfo
from miax.neural import NeuralEngine
from miax.providers.base import ChatProvider, ModelConnection
from miax.providers.errors import ProviderError

class Provider:
    async def complete(self, messages, *, model):
        return "Reply"

async def run():
    core = Core()
    await core.start()
    neural = NeuralEngine({"test": ModelConnection("test", "Test", "test", Provider())})
    try:
        reply = await ConversationRunner(neural, "").reply([], connection_id="test", model="test")
        assert reply.content == "Reply"
    finally:
        await neural.aclose()
        await core.stop()

asyncio.run(run())
assert not any(name in sys.modules for name in ('fastapi', 'httpx', 'miax.http_api', 'miax.http_status'))
''', str(Path(__file__).resolve().parents[1] / 'src')], check=True)

    def test_http_mapping_keeps_transport_state_out_of_provider_errors(self):
        for code, status in [('connection_not_available', 409), ('model_not_available', 409),
                             ('model_not_supported', 409), ('provider_timeout', 504),
                             ('provider_unavailable', 503), ('provider_busy', 503),
                             ('provider_auth', 401), ('provider_limit', 429),
                             ('selection_unavailable', 409), ('setting_unknown', 409),
                             ('capability_unsupported', 409), ('invalid_setting', 422),
                             ('invalid_response', 502), ('unknown_failure', 502)]:
            with self.subTest(code=code):
                error = ProviderError(code, 'Safe failure')
                self.assertEqual(error_status(error), status)
                self.assertFalse(hasattr(error, "status"))
