"""Cleanup for owned subprocesses."""

import asyncio
from collections.abc import Sequence
import os
from pathlib import Path


async def terminate(process: asyncio.subprocess.Process) -> None:
    """Stop only a process owned by this operation, with a bounded grace period."""
    if process.returncode is None:
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(process.wait(), 2)
        except TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()


def isolated_environment(directory: Path) -> dict[str, str]:
    """Provide a private working home without inheriting application credentials."""
    root = str(directory)
    environment = {
        "HOME": root,
        "PATH": os.defpath,
        "LANG": "C.UTF-8",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYINSTALLER_RESET_ENVIRONMENT": "1",
    }
    if os.name == "nt":
        environment.update({"USERPROFILE": root, "TEMP": root, "TMP": root})
        for key in ("SYSTEMROOT", "WINDIR"):
            if key in os.environ:
                environment[key] = os.environ[key]
    else:
        environment["TMPDIR"] = root
    return environment


def capture_worker_command(command: Sequence[str]) -> tuple[str, ...]:
    if isinstance(command, (str, bytes)):
        raise ValueError("A worker command must be a sequence of arguments.")
    captured = tuple(command)
    if (not captured or any(not isinstance(value, str) or not value or "\0" in value for value in captured)
            or not Path(captured[0]).is_absolute()):
        raise ValueError("A worker command must start with an absolute executable path.")
    return captured


class OutputLimitExceeded(Exception):
    pass


async def communicate_limited(process: asyncio.subprocess.Process, data: bytes, limit: int) -> bytes:
    """Exchange bounded output while concurrently supplying input to an owned process."""
    if process.stdin is None or process.stdout is None:
        raise RuntimeError("The process does not have the required pipes.")

    async def write_input() -> None:
        try:
            process.stdin.write(data)
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            # The exit status below reports a worker that stopped reading early.
            pass
        finally:
            process.stdin.close()

    writer = asyncio.create_task(write_input())
    try:
        output = bytearray()
        while chunk := await process.stdout.read(min(65536, limit + 1 - len(output))):
            output.extend(chunk)
            if len(output) > limit:
                raise OutputLimitExceeded
        await writer
        await process.wait()
        return bytes(output)
    finally:
        if not writer.done():
            writer.cancel()
        await asyncio.gather(writer, return_exceptions=True)
