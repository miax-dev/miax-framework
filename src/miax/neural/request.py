"""In-process inference execution, independent of any operation or provider."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass, replace
from datetime import UTC, datetime
import logging
from typing import Literal, Protocol

from miax.identity import Identity, IdentityError, IdentityRegistry
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import InferenceReceipt

log = logging.getLogger(__name__)

type RequestStatus = Literal['submitted', 'running', 'succeeded', 'failed', 'cancelled']


class InferenceOperation[Output, Delta](Protocol):
    """One captured invocation. Outputs and deltas must be immutable values.

    ``run`` owns and closes its upstream resources, but not shared transports.
    Clean exhaustion means success; failures must raise, including truncation.
    """

    def initial_output(self) -> Output: ...
    def run(self) -> AsyncGenerator[Delta | ReceiptUpdate, None]: ...
    def accumulate(self, output: Output, delta: Delta) -> Output: ...


@dataclass(frozen=True)
class RequestReceipt:
    """Lifecycle timing plus available provider evidence, including on failure."""

    submitted_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    inference: InferenceReceipt | None = None


@dataclass(frozen=True)
class ReceiptUpdate:
    receipt: InferenceReceipt


@dataclass(frozen=True)
class InferenceFailure:
    code: str
    message: str


@dataclass(frozen=True)
class InferenceSnapshot[Output]:
    request_id: Identity
    revision: int
    status: RequestStatus
    output: Output
    receipt: RequestReceipt
    error: InferenceFailure | None = None

    @property
    def terminal(self) -> bool:
        return self.status in {'succeeded', 'failed', 'cancelled'}


@dataclass(frozen=True)
class InferenceDelta[Delta]:
    request_id: Identity
    revision: int
    delta: Delta


type InferenceEvent[Output, Delta] = InferenceSnapshot[Output] | InferenceDelta[Delta]


class InferenceCancelled(ProviderError):
    def __init__(self):
        super().__init__('inference_cancelled', 'The inference request was cancelled.')


class ObserverLagged(ProviderError):
    def __init__(self):
        super().__init__('observer_lagged', 'The observer fell behind. Subscribe again for a current snapshot.')


class RequestHandle[Output, Delta]:
    """A submitted invocation, retained by its engine until execution finishes."""

    def __init__(self, operation: InferenceOperation[Output, Delta], *, observer_buffer: int,
                 identity: Identity, identities: IdentityRegistry, issuer: Identity):
        if not isinstance(observer_buffer, int) or isinstance(observer_buffer, bool) or observer_buffer < 1:
            raise ValueError('observer_buffer must be a positive integer.')
        loop = asyncio.get_running_loop()
        self.id, self._identities, self._issuer = identity, identities, issuer
        self._snapshot = InferenceSnapshot(self.id, 0, 'submitted', operation.initial_output(),
                                           RequestReceipt(datetime.now(UTC)))
        self._observer_buffer = observer_buffer
        self._observers: set[asyncio.Queue[InferenceEvent[Output, Delta] | ObserverLagged]] = set()
        self._done = asyncio.Event()
        self._cancel_requested = False
        self._task = loop.create_task(self._run(operation), name=f'inference:{self.id}')
        self._task.add_done_callback(self._task_finished)

    @property
    def snapshot(self) -> InferenceSnapshot[Output]:
        return self._snapshot

    async def result(self) -> Output:
        """Wait without transferring the waiter's cancellation to the request."""
        await self._done.wait()
        snapshot = self._snapshot
        if snapshot.status == 'cancelled':
            raise InferenceCancelled()
        if snapshot.error is not None:
            raise ProviderError(snapshot.error.code, snapshot.error.message)
        return snapshot.output

    def events(self) -> AsyncGenerator[InferenceEvent[Output, Delta], None]:
        """Subscribe on first iteration: a snapshot, then live deltas/states."""
        async def observe():
            queue: asyncio.Queue[InferenceEvent[Output, Delta] | ObserverLagged] = asyncio.Queue(self._observer_buffer)
            # Registration and snapshot capture share one event-loop turn.
            snapshot = self._snapshot
            if not snapshot.terminal:
                self._observers.add(queue)
            try:
                yield snapshot
                if snapshot.terminal:
                    return
                while True:
                    event = await queue.get()
                    if isinstance(event, ObserverLagged):
                        raise event
                    yield event
                    if isinstance(event, InferenceSnapshot) and event.terminal:
                        return
            finally:
                self._observers.discard(queue)
        return observe()

    def cancel(self) -> bool:
        """Request cooperative cancellation once. Await ``aclose`` for cleanup."""
        if self._snapshot.terminal or self._cancel_requested:
            return False
        self._cancel_requested = True
        self._task.cancel()
        return True

    async def aclose(self) -> None:
        """Cancel unfinished execution and wait for its upstream cleanup."""
        self.cancel()
        await self._done.wait()

    def _publish(self, event: InferenceEvent[Output, Delta]) -> None:
        for queue in tuple(self._observers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                # Disconnect only this observer, releasing its buffered output.
                self._observers.discard(queue)
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait(ObserverLagged())

    def _finish(self, status: RequestStatus, error: InferenceFailure | None = None) -> None:
        self._snapshot = replace(self._snapshot, revision=self._snapshot.revision + 1,
                                 status=status, error=error,
                                 receipt=replace(self._snapshot.receipt, finished_at=datetime.now(UTC)))
        self._publish(self._snapshot)
        self._observers.clear()
        try:
            self._release_identity()
        finally:
            self._done.set()

    def _release_identity(self) -> None:
        try:
            self._identities.retire(self.id, issuer=self._issuer)
        except IdentityError as error:
            if error.code != 'retired':
                raise

    def _task_finished(self, task: asyncio.Task[None]) -> None:
        # A task cancelled before its coroutine starts cannot run its cleanup.
        if task.cancelled() and not self._snapshot.terminal:
            error = InferenceCancelled()
            self._finish('cancelled', InferenceFailure(error.code, str(error)))
        elif not task.cancelled() and task.exception() is not None and not self._snapshot.terminal:
            log.error('Inference request %s terminated unexpectedly.', str(self.id))
            self._finish('failed', InferenceFailure('inference_failed', 'The inference operation failed.'))

    async def _run(self, operation: InferenceOperation[Output, Delta]) -> None:
        self._snapshot = replace(self._snapshot, revision=1, status='running',
                                 receipt=replace(self._snapshot.receipt, started_at=datetime.now(UTC)))
        self._publish(self._snapshot)
        try:
            async with aclosing(operation.run()) as deltas:
                async for delta in deltas:
                    if self._cancel_requested:
                        break
                    if isinstance(delta, ReceiptUpdate):
                        self._snapshot = replace(
                            self._snapshot, revision=self._snapshot.revision + 1,
                            receipt=replace(self._snapshot.receipt, inference=delta.receipt))
                        self._publish(self._snapshot)
                    else:
                        self._snapshot = replace(self._snapshot, revision=self._snapshot.revision + 1,
                                                 output=operation.accumulate(self._snapshot.output, delta))
                        self._publish(InferenceDelta(self.id, self._snapshot.revision, delta))
                    # Buffered transports may yield without ever suspending.
                    await asyncio.sleep(0)
        except asyncio.CancelledError:
            self._cancel_requested = True
        except ProviderError as error:
            self._finish('failed', InferenceFailure(error.code, str(error)))
            return
        except Exception as error:
            # Arbitrary adapter errors are not safe public error messages.
            log.error('Inference request %s failed with %s.', str(self.id), type(error).__name__)
            self._finish('failed', InferenceFailure('inference_failed', 'The inference operation failed.'))
            return
        if self._cancel_requested:
            error = InferenceCancelled()
            self._finish('cancelled', InferenceFailure(error.code, str(error)))
        else:
            self._finish('succeeded')
