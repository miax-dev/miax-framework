"""Cleanup for owned subprocesses."""

import asyncio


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
