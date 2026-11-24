"""Actual audio preparation and owned-worker lifecycle; no model downloads."""
import asyncio
import io
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from miax.audio import AudioClip, AudioError, FFmpegAudioProcessor, PreparedAudio, PyAVAudioProcessor
from miax.neural.speech.local import _worker
from miax.neural.speech.local.piper import PiperProvider
from miax.neural.speech.local.pywhispercpp import PyWhisperCppProvider
from miax.neural.speech.local.whisper_cpp import WhisperCppProvider
from miax.neural.speech.synthesis import VoiceProfile
from miax.neural.errors import ProviderError


def wav(seconds=1, channels=2, rate=8000):
    output = io.BytesIO()
    with wave.open(output, "wb") as clip:
        clip.setnchannels(channels)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(struct.pack("<h", 2000) * int(rate * channels * seconds))
    return output.getvalue()


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required for actual audio preparation")
class AudioTests(unittest.IsolatedAsyncioTestCase):
    async def test_conversion_and_explicit_processing_paths(self):
        processor = FFmpegAudioProcessor()
        raw = await processor.prepare(AudioClip(wav(), "audio/wav", False))
        enhanced = await processor.prepare(AudioClip(wav(), "audio/wav", True))
        self.assertEqual(raw.sample_rate, 16000)
        self.assertAlmostEqual(raw.duration_seconds, 1, places=2)
        self.assertIn("ffmpeg_light_denoise", raw.processing)
        self.assertNotIn("ffmpeg_light_denoise", enhanced.processing)
        self.assertIn("device_noise_suppression", enhanced.processing)
        with wave.open(io.BytesIO(raw.wav())) as result:
            self.assertEqual((result.getnchannels(), result.getsampwidth(), result.getframerate()), (1, 2, 16000))

    async def test_invalid_oversize_and_decoded_duration_are_rejected(self):
        for clip, code in [(AudioClip(b"", "audio/wav"), "empty_audio"),
                           (AudioClip(b"x", "text/plain"), "unsupported_audio"),
                           (AudioClip(b"x" * 101, "audio/wav"), "audio_too_large")]:
            with self.assertRaises(AudioError) as error:
                await FFmpegAudioProcessor(max_bytes=100).prepare(clip)
            self.assertEqual(error.exception.code, code)
        with self.assertRaises(AudioError) as error:
            await FFmpegAudioProcessor(max_seconds=1).prepare(AudioClip(wav(1.5), "audio/wav"), denoise=False)
        self.assertEqual(error.exception.code, "audio_too_long")
        with self.assertRaises(AudioError):
            await FFmpegAudioProcessor().prepare(AudioClip(b"not audio", "audio/webm"))


class AudioProcessTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelling_preparation_terminates_its_process(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / "ready"
            spawn = asyncio.create_subprocess_exec
            process = None

            async def start_controlled(executable, *args, **kwargs):
                nonlocal process
                script = f"import time; from pathlib import Path; Path({str(receipt)!r}).touch(); time.sleep(60)"
                process = await spawn(executable, "-c", script, **kwargs)
                return process

            with patch("miax.audio.ffmpeg.asyncio.create_subprocess_exec", side_effect=start_controlled):
                task = asyncio.create_task(FFmpegAudioProcessor(sys._base_executable).prepare(AudioClip(wav(), "audio/wav")))
                try:
                    async with asyncio.timeout(5):
                        while not receipt.exists():
                            await asyncio.sleep(.01)
                finally:
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
            self.assertIsNotNone(process.returncode)


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.model = Path(self.directory.name) / "small.en.bin"
        self.model.write_bytes(b"controlled model fixture")
        self.executable = Path(__file__).with_name("whisper_stub.py")
        if os.name == "nt":
            stub = self.executable
            self.executable = Path(sys._base_executable)
            spawn = asyncio.create_subprocess_exec

            async def start_stub(executable, *args, **kwargs):
                return await spawn(executable, str(stub), *args, **kwargs)

            self.enterContext(patch("miax.neural.speech.local.whisper_cpp.asyncio.create_subprocess_exec", side_effect=start_stub))

    async def test_segmented_output_warm_worker_binary_upload_and_cleanup(self):
        worker = WhisperCppProvider(self.executable, self.model)
        try:
            first = await worker.transcribe_clip(PreparedAudio(b"\x01\x00" * 1600), language="en")
            process = worker._process
            pid = process.pid
            self.assertEqual(first.text, "A reusable speech module.")
            receipt = Path(worker._directory.name) / "request.bin"
            self.assertIn(b"RIFF", receipt.read_bytes())
            await worker.transcribe_clip(PreparedAudio(b"\x02\x00" * 1600), language="en")
            self.assertEqual(worker._process.pid, pid)
            private = Path(worker._directory.name)
        finally:
            await worker.close()
        self.assertFalse(private.exists())
        self.assertIsNotNone(process.returncode)

    async def test_cancel_kills_inference_and_next_explicit_request_restarts(self):
        hanging = self.model.with_name("hang.bin")
        hanging.write_bytes(b"controlled hanging fixture")
        worker = WhisperCppProvider(self.executable, hanging)
        task = asyncio.create_task(worker.transcribe_clip(PreparedAudio(b"\x01\x00" * 1600), language="en"))
        async with asyncio.timeout(5):
            while not worker._directory or not (Path(worker._directory.name) / "request.bin").exists():
                await asyncio.sleep(.01)
        process = worker._process
        pid = process.pid
        private = Path(worker._directory.name)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(private.exists())
        self.assertIsNotNone(process.returncode)
        worker.model = self.model
        try:
            self.assertTrue((await worker.transcribe_clip(PreparedAudio(b"\x01\x00" * 1600), language="en")).text)
            self.assertNotEqual(pid, worker._process.pid)
        finally:
            await worker.close()

    async def test_missing_runtime_and_language_fail_without_substitution(self):
        worker = WhisperCppProvider(Path(self.directory.name) / "missing", self.model)
        with self.assertRaises(ProviderError):
            await worker.transcribe_clip(PreparedAudio(b"\x00\x00"), language="en")
        with self.assertRaises(ProviderError):
            await worker.transcribe_clip(PreparedAudio(b"\x00\x00"), language="hi")


class OptionalProviderWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.site = self.root / "site"
        self.site.mkdir()
        self.command = (str(Path(sys.executable).resolve()), "-I", "-S", str(Path(_worker.__file__).resolve()))
        self.enterContext(patch.dict(os.environ, {"MIAX_TEST_SECRET": "not for the worker"}))

    def fake_whisper(self, model_name: str) -> PyWhisperCppProvider:
        package = self.site / "pywhispercpp"
        package.mkdir(exist_ok=True)
        (package / "__init__.py").write_text("")
        (package / "model.py").write_text('''import os, time
from pathlib import Path
class Native:
    @staticmethod
    def whisper_is_multilingual(context):
        return "english" not in context
pw = Native()
class Segment:
    text = " A reusable speech module. "
class Model:
    @staticmethod
    def available_languages():
        return ["en", "fr"]
    def __init__(self, path, **kwargs):
        self._ctx = path
    def transcribe(self, audio):
        if "MIAX_TEST_SECRET" in os.environ:
            raise RuntimeError("The host environment leaked.")
        Path(self._ctx).with_suffix(".started").touch()
        if "hang" in self._ctx:
            time.sleep(60)
        return [Segment()]
''')
        (self.site / "numpy.py").write_text('''class Array:
    def astype(self, dtype):
        return self
    def __truediv__(self, divisor):
        return self
float32 = object()
def frombuffer(data, dtype):
    return Array()
''')
        model = self.root / model_name
        model.touch()
        return PyWhisperCppProvider(self.command, self.site, model, model_name="selected", language="en")

    async def test_warm_worker_cancellation_restart_and_private_environment(self):
        worker = self.fake_whisper("hang.bin")
        self.addAsyncCleanup(worker.close)
        task = asyncio.create_task(worker.transcribe_clip(PreparedAudio(b"\x01\x00" * 100)))
        async with asyncio.timeout(5):
            while not (self.root / "hang.started").exists():
                await asyncio.sleep(.01)
        process = worker._process
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIsNotNone(process.returncode)
        worker.model = self.root / "ready.bin"
        worker.model.touch()
        first = await worker.transcribe_clip(PreparedAudio(b"\x01\x00" * 100))
        process = worker._process
        second = await worker.transcribe_clip(PreparedAudio(b"\x02\x00" * 100))
        self.assertEqual(first.text, "A reusable speech module.")
        self.assertEqual(second.language, "en")
        self.assertIs(worker._process, process)
        with self.assertRaises(ProviderError) as caught:
            await worker.transcribe_clip(PreparedAudio(b"\x01"), language="fr")
        self.assertEqual(caught.exception.code, "unsupported_language")

    async def test_english_only_model_rejects_another_explicit_language(self):
        worker = self.fake_whisper("english.bin")
        worker.language = "fr"
        self.addAsyncCleanup(worker.close)
        with self.assertRaises(ProviderError) as caught:
            await worker.transcribe_clip(PreparedAudio(b"\x01\x00"))
        self.assertEqual(caught.exception.code, "unsupported_language")

    async def test_piper_worker_uses_selected_environment_without_host_secrets(self):
        package = self.site / "piper"
        package.mkdir()
        (package / "__init__.py").write_text("")
        (package / "__main__.py").write_text('''import os, sys, wave
from pathlib import Path
def main():
    if "MIAX_TEST_SECRET" in os.environ or Path.cwd().resolve() != Path(os.environ["HOME"]).resolve():
        raise RuntimeError("The host environment leaked.")
    if sys.stdin.read() != "hello":
        raise ValueError("Unexpected input.")
    path = sys.argv[sys.argv.index("--output-file") + 1]
    with wave.open(path, "wb") as audio:
        audio.setnchannels(1); audio.setsampwidth(2); audio.setframerate(22050)
        audio.writeframes(b"\\x01\\x00" * 100)
''')
        model = self.root / "voice.onnx"
        model.touch()
        Path(str(model) + ".json").write_text("{}")
        profile = VoiceProfile("selected", model)
        worker = PiperProvider(Path(self.command[0]), {"selected": profile}, module=False,
                               command_prefix=(*self.command[1:], "synthesize", "--site", str(self.site)),
                               isolate_environment=True)
        self.addAsyncCleanup(worker.close)
        audio = await worker.synthesize_clip("hello", profile=profile)
        self.assertTrue(audio.content.startswith(b"RIFF"))

    async def test_audio_worker_output_is_bounded_and_environment_is_private(self):
        (self.site / "av").mkdir()
        code = '''import os, sys
from pathlib import Path
if "MIAX_TEST_SECRET" in os.environ or Path.cwd().resolve() != Path(os.environ["HOME"]).resolve():
    sys.exit(5)
sys.stdin.buffer.read()
sys.stdout.buffer.write(b"\\x00" * 32002)
'''
        command = (str(Path(sys.executable).resolve()), "-I", "-S", "-c", code)
        processor = PyAVAudioProcessor(command, self.site, max_seconds=1)
        with self.assertRaises(AudioError) as caught:
            await processor.prepare(AudioClip(wav(), "audio/wav"), denoise=False)
        self.assertEqual(caught.exception.code, "audio_too_long")

    async def test_cancelling_audio_worker_terminates_its_process(self):
        (self.site / "av").mkdir()
        receipt = self.root / "audio-started"
        code = f"import time; from pathlib import Path; Path({str(receipt)!r}).touch(); time.sleep(60)"
        command = (str(Path(sys.executable).resolve()), "-I", "-S", "-c", code)
        spawn = asyncio.create_subprocess_exec
        process = None

        async def start_controlled(*args, **kwargs):
            nonlocal process
            process = await spawn(*args, **kwargs)
            return process

        with patch("miax.audio.pyav.asyncio.create_subprocess_exec", side_effect=start_controlled):
            task = asyncio.create_task(PyAVAudioProcessor(command, self.site).prepare(AudioClip(wav(), "audio/wav")))
            async with asyncio.timeout(5):
                while not receipt.exists():
                    await asyncio.sleep(.01)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertIsNotNone(process.returncode)
