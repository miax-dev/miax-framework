"""Owned, warm whisper.cpp worker on loopback with a private request namespace."""

import asyncio
import os
from pathlib import Path
import tempfile
import socket
from uuid import uuid4

import httpx

from miax.audio import PreparedAudio, terminate
from .transcription import Transcript, TranscriptionError


class WhisperCppTranscriber:
    def __init__(self, executable: Path, model: Path, *, model_name: str = "small.en",
                 startup_timeout: float = 45, timeout: float = 120):
        self.executable, self.model = Path(executable), Path(model)
        self.model_name = model_name
        self.startup_timeout, self.timeout = startup_timeout, timeout
        self._process: asyncio.subprocess.Process | None = None
        self._directory: tempfile.TemporaryDirectory | None = None
        self._client: httpx.AsyncClient | None = None
        self._lock = asyncio.Lock()
        self._loading = False

    @property
    def available(self) -> bool:
        return self.executable.is_file() and os.access(self.executable, os.X_OK) and self.model.is_file()

    @property
    def state(self) -> str:
        if self._loading:
            return "loading"
        if self._process and self._process.returncode is None:
            return "ready"
        return "available" if self.available else "not_setup"

    async def _start(self) -> None:
        if self._process and self._process.returncode is None:
            return
        await self._stop()
        if not self.available:
            raise TranscriptionError("speech_unavailable", "Complete local speech setup to enable dictation.")
        self._loading = True
        # The pinned server release uses TCP. Bind only to loopback and put every
        # route behind an unpredictable, app-private request namespace.
        self._directory = tempfile.TemporaryDirectory(prefix="miax-stt-", dir="/tmp" if os.name == "posix" else None)
        root = Path(self._directory.name)
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        namespace = "/" + uuid4().hex
        try:
            self._process = await asyncio.create_subprocess_exec(
                str(self.executable.resolve()), "--model", str(self.model.resolve()),
                "--host", "127.0.0.1", "--port", str(port), "--request-path", namespace, "--language", "en",
                "--suppress-nst", "--threads", "4", "--public", str(root),
                cwd=root, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            self._client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}{namespace}/", timeout=self.timeout, trust_env=False)
            async with asyncio.timeout(self.startup_timeout):
                while True:
                    if self._process.returncode is not None:
                        raise TranscriptionError("speech_unavailable", "The local speech worker could not start.")
                    try:
                        response = await self._client.get("health", timeout=.5)
                        if response.status_code == 200 and response.json().get("status") == "ok":
                            break
                    except httpx.TransportError:
                        pass
                    await asyncio.sleep(.1)
        except BaseException:
            await self._stop()
            raise
        finally:
            self._loading = False

    async def transcribe(self, audio: PreparedAudio, *, language: str = "en") -> Transcript:
        if language != "en":
            raise TranscriptionError("unsupported_language", "This English model requires language 'en'.")
        async with self._lock:
            try:
                await self._start()
                assert self._client is not None
                response = await self._client.post("inference", files={"file": ("clip.wav", audio.wav(), "audio/wav")},
                    data={"response_format": "json", "language": language, "translate": "false",
                          "temperature": "0", "temperature_inc": "0", "no_context": "true"})
                if response.status_code != 200:
                    raise TranscriptionError("transcription_failed", "The speech model could not transcribe this recording.")
                text = response.json().get("text")
                if not isinstance(text, str) or len(text) > 16000:
                    raise ValueError("Invalid transcription response")
                # whisper.cpp adds a newline per decoding segment, not per paragraph.
                segments = (line.strip() for line in text.splitlines())
                return Transcript(" ".join(segment for segment in segments if segment), language, self.model_name)
            except asyncio.CancelledError:
                # Disconnecting an HTTP request alone cannot prove inference has
                # stopped. Terminate our worker before acknowledging cancellation.
                await self._stop()
                raise
            except (TimeoutError, httpx.HTTPError, ValueError, OSError) as error:
                await self._stop()
                raise TranscriptionError("transcription_failed", "Local transcription failed or timed out. Try again.") from error

    async def _stop(self) -> None:
        if self._process:
            await terminate(self._process)
            self._process = None
        if self._client:
            await self._client.aclose()
            self._client = None
        if self._directory:
            self._directory.cleanup()
            self._directory = None

    async def close(self) -> None:
        async with self._lock:
            await self._stop()
