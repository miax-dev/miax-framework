"""Caller-owned text recovery; individual Neural requests still execute once."""

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Protocol

from miax.neural.catalog.catalog import ModelReference
from miax.neural.engine import NeuralEngine
from miax.neural.text.messages import Message, ToolCall, ToolSpec
from miax.neural.request import (
    InferenceFailure, InferenceOperation, RequestHandle, RequestReceipt, RequestStatus,
)
from miax.neural.text.generation import TextGeneration
from miax.neural.errors import ProviderError
from miax.neural.providers.capabilities import SettingValue, capture_settings

_TRANSIENT_FAILURES = frozenset({'provider_unavailable', 'provider_timeout', 'provider_busy'})


class AuthorizedTextAttempt(InferenceOperation[Message, str | ToolCall], Protocol):
    """Caller-supplied guard that executes the captured text operation unchanged."""

    @property
    def operation(self) -> TextGeneration: ...


@dataclass(frozen=True)
class RecoveryAttempt:
    number: int
    request_id: str
    reference: ModelReference
    status: RequestStatus
    output: Message
    receipt: RequestReceipt
    error: InferenceFailure | None


@dataclass(frozen=True)
class RecoveryStarted:
    number: int
    reference: ModelReference
    request: RequestHandle[Message, str | ToolCall]


@dataclass(frozen=True)
class RecoveryFinished:
    attempt: RecoveryAttempt


@dataclass(frozen=True)
class RecoveryCompleted:
    output: Message
    attempts: tuple[RecoveryAttempt, ...]


type RecoveryEvent = RecoveryStarted | RecoveryFinished | RecoveryCompleted


class RecoveryError(ProviderError):
    def __init__(self, cause: ProviderError, attempts: Sequence[RecoveryAttempt]):
        super().__init__(cause.code, str(cause))
        self.cause = cause
        self.attempts = tuple(attempts)


class TextRecovery:
    """Opt in to bounded, different-connection recovery before any output."""

    def __init__(self, *, max_attempts: int):
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError('max_attempts must be a positive integer.')
        self.max_attempts = max_attempts

    def run(self, neural: NeuralEngine, reference: ModelReference, messages: Sequence[Message], *,
            tools: Sequence[ToolSpec] = (), settings: Mapping[str, SettingValue] | None = None,
            stream: bool = True,
            authorize: Callable[[TextGeneration], AuthorizedTextAttempt] | None = None) -> AsyncIterator[RecoveryEvent]:
        if not reference.providers:
            raise ValueError('Recovery requires an explicit ordered list of allowed provider connections.')
        captured_messages, captured_tools = deepcopy(tuple(messages)), deepcopy(tuple(tools))
        captured_settings = capture_settings(settings or {})
        features = (('tools',) if captured_tools else ()) + (('streaming',) if stream else ())
        max_attempts = self.max_attempts

        async def generate():
            attempts = []
            used = set()
            candidate = reference
            anchor_model = anchor_variant = None
            while True:
                try:
                    selected = await neural.resolve(candidate, settings=captured_settings, features=features)
                    if anchor_variant is None:
                        anchor_model, anchor_variant = selected.model, selected.variant
                    elif selected.variant != anchor_variant or selected.model != anchor_model:
                        raise ProviderError('identity_changed', 'The selected model or variant changed during recovery.')
                    operation = TextGeneration.from_selection(
                        selected, captured_messages, tools=captured_tools, settings=captured_settings, stream=stream)
                    if authorize is None:
                        request = neural.infer(operation)
                    else:
                        authorized = authorize(operation)
                        if authorized.operation != operation:
                            raise ProviderError('authorization_target_mismatch', 'Authorization changed the captured inference operation.')
                        request = neural.infer(authorized)
                except ProviderError as error:
                    if attempts:
                        raise RecoveryError(error, attempts) from None
                    raise
                used.add(selected.connection.id)
                failure = None
                try:
                    yield RecoveryStarted(len(attempts) + 1, reference, request)
                    try:
                        await request.result()
                    except ProviderError as error:
                        failure = error
                    snapshot = request.snapshot
                    attempt = RecoveryAttempt(
                        len(attempts) + 1, str(request.id), reference, snapshot.status,
                        snapshot.output, snapshot.receipt, snapshot.error)
                finally:
                    await request.aclose()
                attempts.append(attempt)
                yield RecoveryFinished(attempt)
                if failure is None:
                    yield RecoveryCompleted(attempt.output, tuple(attempts))
                    return
                remaining = tuple(provider for provider in reference.providers if provider not in used)
                if (failure.code not in _TRANSIENT_FAILURES
                        or attempt.output.content or attempt.output.tool_calls
                        or len(attempts) >= max_attempts or not remaining
                        or reference.id == selected.offering.id):
                    raise RecoveryError(failure, attempts) from None
                candidate = ModelReference(anchor_variant.id, remaining, reference.requirements)

        return generate()
