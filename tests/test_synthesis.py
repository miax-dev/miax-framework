"""Owned subprocess cancellation and output validation without model downloads."""
import asyncio
import io
import os
from pathlib import Path
import tempfile
import unittest
import wave

from miax.speech.piper import PiperSynthesizer
from miax.speech.synthesis import VoiceProfile, SynthesisError


class SynthesisTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(os.name == "posix", "The synthetic executable uses a POSIX shebang")
    async def test_audio_profile_errors_and_process_cancellation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime, model, receipt = root / "python", root / "voice.onnx", root / "pid"
            model.touch(); Path(str(model) + ".json").write_text("{}")
            runtime.write_text(f'''#!/usr/bin/env python3
import os,sys,time,wave
from pathlib import Path
Path({str(receipt)!r}).write_text(str(os.getpid()))
text=sys.stdin.read()
if text == "hang": time.sleep(60)
output=sys.argv[sys.argv.index("--output-file")+1]
if text == "invalid": Path(output).write_bytes(b"invalid")
else:
 with wave.open(output,"wb") as audio:
  audio.setnchannels(1); audio.setsampwidth(2); audio.setframerate(22050)
  audio.writeframes(b"\\x01\\x10" * 2205)
''')
            runtime.chmod(0o700)
            profile = VoiceProfile("test", model)
            synth = PiperSynthesizer(runtime)
            clip = await synth.synthesize("hello", profile=profile)
            self.assertEqual(clip.media_type, "audio/wav")
            with wave.open(io.BytesIO(clip.content)) as audio:
                self.assertEqual(audio.getnframes(), 2205)
            for text, code in [("invalid", "synthesis_failed"), ("x" * 8001, "invalid_speech_text")]:
                with self.assertRaises(SynthesisError) as error:
                    await synth.synthesize(text, profile=profile)
                self.assertEqual(error.exception.code, code)
            receipt.unlink()
            task = asyncio.create_task(synth.synthesize("hang", profile=profile))
            async with asyncio.timeout(5):
                while not receipt.exists(): await asyncio.sleep(.01)
            pid = int(receipt.read_text())
            task.cancel()
            with self.assertRaises(asyncio.CancelledError): await task
            with self.assertRaises(ProcessLookupError): os.kill(pid, 0)
            self.assertIsNone(synth._process)
            self.assertEqual((await synth.synthesize("again", profile=profile)).media_type, "audio/wav")
            synth.timeout = .05
            with self.assertRaises(SynthesisError) as error:
                await synth.synthesize("hang", profile=profile)
            self.assertEqual(error.exception.code, "synthesis_timeout")
            await synth.close()
            self.assertFalse(synth.available(profile))
