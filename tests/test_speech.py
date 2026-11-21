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

from miax.audio import AudioClip, AudioError, FFmpegAudioProcessor, PreparedAudio
from miax.neural.speech.local.whisper_cpp import WhisperCppProvider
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
