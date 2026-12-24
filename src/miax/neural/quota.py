"""Remaining request allowance per connection, from provider reports and the host's own counts.

The tracker never guesses: a connection with no report has unknown quota. A
report is reduced by each request the host makes afterwards, until the next
report or the reported reset time. Rate-limit refusals cool a connection down.
Callers reserve part of the allowance for demanding work by asking for the
amount available above a reserve.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
import time

# Request-count headers used by OpenAI-compatible providers such as Groq and Cerebras.
REMAINING_HEADERS = ('x-ratelimit-remaining-requests', 'x-ratelimit-remaining-requests-day',
                     'x-ratelimit-remaining-requests-minute')
RESET_HEADERS = {'x-ratelimit-remaining-requests': 'x-ratelimit-reset-requests',
                 'x-ratelimit-remaining-requests-day': 'x-ratelimit-reset-requests-day',
                 'x-ratelimit-remaining-requests-minute': 'x-ratelimit-reset-requests-minute'}


def _seconds(value: str | None) -> float | None:
    """Parse reset values such as ``12``, ``12.5s``, ``2m59.56s`` or ``1h``."""
    if not value:
        return None
    text, total, number = value.strip().lower(), 0.0, ''
    try:
        if text.replace('.', '', 1).isdigit():
            return float(text)
        for char in text:
            if char.isdigit() or char == '.':
                number += char
                continue
            if char not in 'hms' or not number:
                return None
            total += float(number) * {'h': 3600, 'm': 60, 's': 1}[char]
            number = ''
    except ValueError:
        return None
    if number:
        return None
    return total if math.isfinite(total) else None


@dataclass(frozen=True)
class QuotaState:
    remaining: int | None
    reset_at: float | None
    cooling_until: float
    source: str | None


class QuotaTracker:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._reported: dict[str, tuple[int, float | None, str]] = {}
        self._used: dict[str, int] = {}
        self._cooling: dict[str, float] = {}

    def report(self, connection: str, remaining: int, *, reset_in: float | None = None,
               source: str = 'provider') -> None:
        if type(remaining) is not int or remaining < 0:
            raise ValueError('Remaining quota must be a nonnegative integer.')
        if reset_in is not None and (not math.isfinite(reset_in) or reset_in < 0):
            raise ValueError('Reset time must be a nonnegative number of seconds.')
        now = self._clock()
        self._reported[connection] = (remaining, now + reset_in if reset_in is not None else None, source)
        self._used[connection] = 0

    def observe_headers(self, connection: str, headers: Mapping[str, str]) -> bool:
        """Record the most constraining request allowance the provider reported; return whether any was found."""
        lowered = {key.lower(): value for key, value in headers.items()}
        found: list[tuple[int, float | None]] = []
        for name in REMAINING_HEADERS:
            value = lowered.get(name)
            if value is None:
                continue
            try:
                remaining = int(value)
            except ValueError:
                continue
            if remaining >= 0:
                found.append((remaining, _seconds(lowered.get(RESET_HEADERS[name]))))
        if not found:
            return False
        remaining, reset_in = min(found, key=lambda item: item[0])
        self.report(connection, remaining, reset_in=reset_in, source='headers')
        return True

    def used(self, connection: str) -> None:
        """Count one request made through this connection."""
        self._used[connection] = self._used.get(connection, 0) + 1

    def limited(self, connection: str, *, retry_after: float | None = None) -> None:
        """The provider refused a request for its limit: cool down, and treat a report as exhausted."""
        now = self._clock()
        self._cooling[connection] = now + (retry_after if retry_after is not None and retry_after > 0 else 60)
        if connection in self._reported:
            _, reset_at, source = self._reported[connection]
            self._reported[connection] = (0, reset_at, source)
            self._used[connection] = 0

    def state(self, connection: str) -> QuotaState:
        now = self._clock()
        cooling = self._cooling.get(connection, 0)
        reported = self._reported.get(connection)
        if reported is None:
            return QuotaState(None, None, cooling, None)
        remaining, reset_at, source = reported
        if reset_at is not None and now >= reset_at:
            del self._reported[connection]
            self._used.pop(connection, None)
            return QuotaState(None, None, cooling, None)
        return QuotaState(max(0, remaining - self._used.get(connection, 0)), reset_at, cooling, source)

    def available(self, connection: str) -> bool:
        return self._clock() >= self._cooling.get(connection, 0)

    def remaining(self, connection: str) -> int | None:
        return self.state(connection).remaining
