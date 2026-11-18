"""Owned subprocess cancellation and output validation without model downloads."""
import asyncio
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from miax.neural.speech.local.piper import PiperProvider
from miax.neural.speech.synthesis import VoiceProfile
from miax.neural.errors import ProviderError


class SynthesisTests(unittest.IsolatedAsyncioTestCase):
    async def test_audio_profile_errors_and_process_cancellation(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"PYTHONPATH": directory}):
            root = Path(directory)
            runtime, model, receipt = root / "piper.py", root / "voice.onnx", root / "ready"
            model.touch(); Path(str(model) + ".json").write_text("{}")
            runtime.write_text(f'''import sys,time,wave
from pathlib import Path
Path({str(receipt)!r}).touch()
text=sys.stdin.read()
if text == "hang": time.sleep(60)
output=sys.argv[sys.argv.index("--output-file")+1]
if text == "invalid": Path(output).write_bytes(b"invalid")
else:
 with wave.open(output,"wb") as audio:
  audio.setnchannels(1); audio.setsampwidth(2); audio.setframerate(22050)
  audio.writeframes(b"\\x01\\x10" * 2205)
''')
            profile = VoiceProfile("test", model)
            synth = PiperProvider(Path(sys.executable), {"test": profile})
            clip = await synth.synthesize_clip("hello", profile=profile)
            self.assertEqual(clip.media_type, "audio/wav")
            with wave.open(io.BytesIO(clip.content)) as audio:
                self.assertEqual(audio.getnframes(), 2205)
            for text, code in [("invalid", "synthesis_failed"), ("x" * 8001, "invalid_speech_text")]:
                with self.assertRaises(ProviderError) as error:
                    await synth.synthesize_clip(text, profile=profile)
                self.assertEqual(error.exception.code, code)
            receipt.unlink()
            task = asyncio.create_task(synth.synthesize_clip("hang", profile=profile))
            try:
                async with asyncio.timeout(5):
                    while not receipt.exists():
                        await asyncio.sleep(.01)
                process = synth._process
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            self.assertIsNotNone(process.returncode)
            self.assertIsNone(synth._process)
            self.assertEqual((await synth.synthesize_clip("again", profile=profile)).media_type, "audio/wav")
            synth.timeout = .05
            with self.assertRaises(ProviderError) as error:
                await synth.synthesize_clip("hang", profile=profile)
            self.assertEqual(error.exception.code, "synthesis_timeout")
            await synth.close()
            self.assertFalse(synth.available(profile))

    async def test_standalone_executable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable, model = root / "piper", root / "voice.onnx"
            model.touch(); Path(str(model) + ".json").write_text("{}")
            executable.write_text(f'''#!{sys.executable}
import sys,wave
assert "-m" not in sys.argv
sys.stdin.read()
with wave.open(sys.argv[sys.argv.index("--output-file")+1],"wb") as audio:
 audio.setnchannels(1); audio.setsampwidth(2); audio.setframerate(22050)
 audio.writeframes(b"\\x01\\x10" * 2205)
''')
            executable.chmod(0o755)
            synth = PiperProvider(executable, {}, module=False)
            self.assertEqual((await synth.synthesize_clip("hello", profile=VoiceProfile("test", model))).media_type, "audio/wav")
            await synth.close()
