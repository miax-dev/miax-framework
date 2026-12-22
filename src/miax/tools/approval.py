"""One-run approval requests owned by the host, never by a tool caller.

Authentication and presentation belong to the host. This ledger binds its
decisions to immutable action data and prevents expiration/replay from becoming
authorization. It does not infer approval from text or a claimed user role.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import math
import time
from uuid import uuid4


class ApprovalError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class ApprovalRequest:
    id: str
    action_json: str
    expires_at: float
    state: str = "pending"

    @property
    def action(self) -> dict:
        return json.loads(self.action_json)


class ApprovalLedger:
    """Bounded, in-memory requests; authorization never survives process restart."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, capacity: int = 256):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Approval capacity must be positive.")
        self._clock = clock
        self._capacity = capacity
        self._requests: dict[str, ApprovalRequest] = {}

    @staticmethod
    def _encode(action: Mapping) -> str:
        if not isinstance(action, Mapping) or not action:
            raise ValueError("An approval needs an action.")
        return json.dumps(dict(action), sort_keys=True, separators=(",", ":"), allow_nan=False)

    def propose(self, action: Mapping, *, ttl: float) -> ApprovalRequest:
        if not isinstance(ttl, (float, int)) or isinstance(ttl, bool) or not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("An approval needs a finite, positive expiration.")
        now = self._clock()
        self._requests = {
            identifier: request for identifier, request in self._requests.items()
            if request.expires_at > now and request.state in {"pending", "approved"}
        }
        if len(self._requests) >= self._capacity:
            raise ApprovalError("approval_capacity", "Too many approval requests are awaiting a decision.")
        request = ApprovalRequest(uuid4().hex, self._encode(action), now + ttl)
        self._requests[request.id] = request
        return request

    def get(self, identifier: str) -> ApprovalRequest:
        request = self._requests.get(identifier)
        if request is None:
            raise ApprovalError("approval_not_available", "The approval request is no longer available.")
        if request.expires_at <= self._clock():
            self._requests.pop(identifier)
            raise ApprovalError("approval_expired", "The approval request expired; review a new request.")
        return request

    def decide(self, identifier: str, action: Mapping, *, approve: bool) -> ApprovalRequest:
        """Called only after the host authenticates the user's decision."""
        request = self.get(identifier)
        if type(approve) is not bool:
            raise ValueError("Approval must be an explicit boolean decision.")
        if request.state != "pending":
            raise ApprovalError("approval_decided", "The approval request already has a decision.")
        if request.action_json != self._encode(action):
            raise ApprovalError("approval_changed", "The action changed; a new approval is required.")
        decided = ApprovalRequest(request.id, request.action_json, request.expires_at,
                                  "approved" if approve else "declined")
        self._requests[identifier] = decided
        return decided

    def consume(self, identifier: str, action: Mapping) -> None:
        """Consume before executing; execution failure never restores permission."""
        request = self.get(identifier)
        if request.state != "approved":
            raise ApprovalError("approval_required", "The action has not been approved.")
        if request.action_json != self._encode(action):
            self._requests.pop(identifier)
            raise ApprovalError("approval_changed", "The action changed; a new approval is required.")
        self._requests.pop(identifier)
