"""Speech request contracts and actual owned-worker cancellation, without models."""

import asyncio
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from miax.audio import AudioClip, PreparedAudio
from miax.neural import (
    Capabilities, ModelCatalog, ModelReference, NeuralEngine, ProviderReceipt,
    SettingCapability,
)
from miax.neural.speech.operations import SpeechSynthesis, SpeechTranscription
from miax.neural.providers.contracts import ModelConnection
from miax.neural.errors import ProviderError
from miax.neural.speech.local.piper import PiperProvider
from miax.neural.speech.synthesis import VoiceProfile
from miax.neural.speech.transcription import Transcript
from miax.neural.speech.local.whisper_cpp import WhisperCppProvider


class NeuralSpeechTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = NeuralEngine()
        self.addAsyncCleanup(self.engine.aclose)

    def connection(self, provider):
        return ModelConnection('speech', 'Local speech', 'local-speech', provider)

    async def test_speech_accepts_provider_settings_and_rejects_undeclared_settings(self):
        received = []
        transcript, clip = Transcript('text', 'en', 'm'), AudioClip(b'RIFF', 'audio/wav')

        class Provider:
            async def discover(self):
                return ()

            async def capabilities(self, model):
                return Capabilities({'speech.transcribe': 'supported', 'speech.speak': 'supported'},
                                    {'quality': SettingCapability('configurable')})

            async def transcribe(self, audio, *, model, settings):
                received.append(settings)
                yield transcript

            async def synthesize(self, text, *, model, settings):
                received.append(settings)
                yield clip

        connection = self.connection(Provider())
        for operation, payload, expected in (
            (SpeechTranscription, PreparedAudio(b'\x01\x00'), transcript),
            (SpeechSynthesis, 'text', clip),
        ):
            request = self.engine.infer(operation(connection, 'm', payload, {'quality': 'high'}))
            self.assertEqual(await request.result(), expected)
            with self.assertRaises(ProviderError) as caught:
                await self.engine.infer(operation(connection, 'm', payload, {'undeclared': True})).result()
            self.assertEqual(caught.exception.code, 'setting_unknown')
        self.assertEqual(received, [{'quality': 'high'}] * 2)

    async def test_metadata_selection_capture_fixed_settings_and_unknown_accounting(self):
        received = []

        class Worker(WhisperCppProvider):
            available = True

            async def transcribe_clip(self, audio, *, language='en'):
                received.append((audio, language))
                return Transcript('', language, 'recognizer')

        worker = provider = Worker(Path('whisper'), Path('weights'), model_name='recognizer')
        connection = self.connection(provider)
        with ModelCatalog(':memory:') as catalog:
            engine = NeuralEngine({'speech': connection}, catalog=catalog)
            self.addAsyncCleanup(engine.aclose)
            offered = (await engine.discover())[0].offerings[0]
            selected = await engine.resolve(ModelReference(offered.id), operation='speech.transcribe')
            settings, processing = {'language': 'en'}, ['decode', 'pcm16']
            request = engine.infer(SpeechTranscription.from_selection(
                selected, PreparedAudio(b'\x01\x00', processing=processing), settings=settings))
            settings['language'] = 'fr'
            processing.clear()
            self.assertEqual(await request.result(), Transcript('', 'en', 'recognizer'))
            self.assertEqual(received[0][0].processing, ('decode', 'pcm16'))
            self.assertEqual(received[0][1], 'en')
            receipt = request.snapshot.receipt.inference
            self.assertEqual(receipt.offering_id, offered.id)
            self.assertIsNone(receipt.provider.model)
            self.assertIsNone(receipt.provider.cost.amount)
            self.assertIsNone(receipt.provider.usage.total_tokens)
            setting = receipt.provider.settings[0]
            self.assertEqual((setting.requested, setting.sent, setting.applied, setting.evidence),
                             ('en', None, 'en', 'fixed'))
            with self.assertRaises(ProviderError) as caught:
                await engine.infer(SpeechTranscription(connection, 'recognizer',
                    PreparedAudio(b'\x01\x00'), {'language': 'fr'})).result()
            self.assertEqual(caught.exception.code, 'setting_fixed')
            self.assertEqual(len(received), 1)
            worker.available = False
            self.assertEqual(await provider.discover(), ())
            with self.assertRaises(ProviderError) as caught:
                await engine.infer(SpeechTranscription(connection, 'recognizer', PreparedAudio(b'\x01\x00'))).result()
            self.assertEqual(caught.exception.code, 'model_not_available')

    async def test_whisper_handle_cancellation_stops_only_owned_worker_and_can_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, hanging = root / 'small.en.bin', root / 'hang.bin'
            model.touch(); hanging.touch()
            executable = Path(__file__).with_name('whisper_stub.py')
            if os.name == 'nt':
                stub, executable = executable, Path(sys._base_executable)
                spawn = asyncio.create_subprocess_exec

                async def start_stub(executable, *args, **kwargs):
                    return await spawn(executable, str(stub), *args, **kwargs)

                self.enterContext(patch('miax.neural.speech.local.whisper_cpp.asyncio.create_subprocess_exec',
                                        side_effect=start_stub))
            worker = WhisperCppProvider(executable, hanging, model_name="recognizer")
            self.addAsyncCleanup(worker.close)
            self.addAsyncCleanup(self.engine.aclose)
            connection = self.connection(worker)
            request = self.engine.infer(SpeechTranscription(connection, 'recognizer', PreparedAudio(b'\x01\x00')))
            async with asyncio.timeout(5):
                while not worker._directory or not (Path(worker._directory.name) / 'request.bin').exists():
                    await asyncio.sleep(.01)
            process, private = worker._process, Path(worker._directory.name)
            await request.aclose()
            self.assertEqual(request.snapshot.status, 'cancelled')
            self.assertIsNone(request.snapshot.output)
            self.assertIsNotNone(process.returncode)
            self.assertFalse(private.exists())
            worker.model = model
            first = await self.engine.infer(
                SpeechTranscription(connection, 'recognizer', PreparedAudio(b'\x01\x00'))).result()
            self.assertEqual(first.text, 'A reusable speech module.')
            process = worker._process
            await self.engine.infer(
                SpeechTranscription(connection, 'recognizer', PreparedAudio(b'\x01\x00'))).result()
            self.assertIs(worker._process, process)
            self.assertIsNone(process.returncode)

    async def test_piper_native_audio_fixed_profile_busy_and_cancellation(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'PYTHONPATH': directory}):
            root = Path(directory)
            model, ready = root / 'voice.onnx', root / 'ready'
            model.touch(); Path(str(model) + '.json').write_text('{}')
            (root / 'piper.py').write_text(f'''import sys,time,wave
from pathlib import Path
text=sys.stdin.read()
Path({str(ready)!r}).touch()
if text == "hang": time.sleep(60)
with wave.open(sys.argv[sys.argv.index("--output-file")+1],"wb") as audio:
 audio.setnchannels(1); audio.setsampwidth(2); audio.setframerate(22050)
 audio.writeframes(b"\\x01\\x10" * 100)
''')
            profile = VoiceProfile('selected-voice', model, length_scale=1.2)
            profiles = {'voice-model': profile}
            synth = PiperProvider(Path(sys.executable), profiles)
            profiles.clear()
            self.addAsyncCleanup(synth.close)
            self.addAsyncCleanup(self.engine.aclose)
            connection = self.connection(synth)
            self.assertEqual([m.id for m in await connection.provider.discover()], ['voice-model'])
            self.assertIsNone(synth._process)
            request = self.engine.infer(SpeechSynthesis(connection, 'voice-model', 'hello',
                {'voice': 'selected-voice', 'length_scale': 1.2}))
            clip = await request.result()
            self.assertEqual(clip.media_type, 'audio/wav')
            self.assertTrue(clip.content.startswith(b'RIFF'))
            receipt = request.snapshot.receipt.inference.provider
            self.assertIsNone(receipt.model)
            self.assertIsNone(receipt.cost.amount)
            self.assertEqual({s.name: s.applied for s in receipt.settings},
                             {'voice': 'selected-voice', 'speaker_id': 0, 'length_scale': 1.2})
            ready.unlink()
            request = self.engine.infer(SpeechSynthesis(connection, 'voice-model', 'hang'))
            async with asyncio.timeout(5):
                while not ready.exists():
                    await asyncio.sleep(.01)
            process = synth._process
            with self.assertRaises(ProviderError) as caught:
                await self.engine.infer(SpeechSynthesis(connection, 'voice-model', 'second')).result()
            self.assertEqual(caught.exception.code, 'synthesis_busy')
            self.assertIsNone(process.returncode)
            await request.aclose()
            self.assertIsNotNone(process.returncode)
            self.assertIsNone(synth._process)
            self.assertEqual(request.snapshot.status, 'cancelled')
            self.assertTrue(synth.available(profile))
            await self.engine.infer(SpeechSynthesis(connection, 'voice-model', 'again')).result()

    async def test_incomplete_duplicate_and_invalid_final_outputs_fail_and_close(self):
        events, closed = [], []

        class Provider:
            async def discover(self):
                return ()

            async def capabilities(self, model):
                return Capabilities({'speech.transcribe': 'supported', 'speech.speak': 'supported'},
                                    {'language': SettingCapability('configurable')})

            async def transcribe(self, *args, **kwargs):
                try:
                    yield ProviderReceipt(request_id='controlled-speech')
                    for event in events:
                        yield event
                finally:
                    closed.append(True)

            synthesize = transcribe

        connection = self.connection(Provider())
        transcript, clip = Transcript('text', 'en', 'm'), AudioClip(b'RIFF', 'audio/wav')
        for operation, outputs, code in (
            (SpeechTranscription(connection, 'm', PreparedAudio(b'\x01\x00')), [], 'response_incomplete'),
            (SpeechTranscription(connection, 'm', PreparedAudio(b'\x01\x00')), [transcript] * 2, 'invalid_response'),
            (SpeechTranscription(connection, 'm', PreparedAudio(b'\x01\x00'),
                                 {'language': 'en'}), [Transcript('text', 'fr', 'm')], 'invalid_response'),
            (SpeechTranscription(connection, 'm', PreparedAudio(b'\x01\x00')), [clip], 'invalid_response'),
            (SpeechSynthesis(connection, 'm', 'text'), [], 'response_incomplete'),
            (SpeechSynthesis(connection, 'm', 'text'), [clip] * 2, 'invalid_response'),
            (SpeechSynthesis(connection, 'm', 'text'), [AudioClip(b'', 'audio/wav')], 'invalid_response'),
            (SpeechSynthesis(connection, 'm', 'text'), [AudioClip(b'x', 'text/plain')], 'invalid_response'),
        ):
            events[:] = outputs
            request = self.engine.infer(operation)
            with self.assertRaises(ProviderError) as caught:
                await request.result()
            self.assertEqual(caught.exception.code, code)
            self.assertEqual(request.snapshot.receipt.inference.provider.request_id, 'controlled-speech')
        self.assertEqual(len(closed), 8)
