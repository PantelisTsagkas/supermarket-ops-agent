"""In-memory rate limiting for the public demo, so strangers cannot run up the OpenAI bill.

Two limits:
- per client: at most N questions in any rolling hour (fair use between visitors)
- daily total: at most M questions per UTC day across everyone (a hard cost ceiling, which
  still holds if someone changes IP address or spoofs a header)

State lives in process memory: fine for one container, and it resets on restart. Several
replicas would need a shared store such as Redis.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Literal

WINDOW = timedelta(hours=1)
MAX_TRACKED_CLIENTS = 10_000


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: Literal["client", "daily"] | None = None
    retry_after_seconds: int = 0


class RateLimiter:
    """Sliding-window limit per client plus a fixed daily cap. A limit of 0 disables it."""

    def __init__(
        self,
        per_client_per_hour: int,
        daily_total: int,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.per_client_per_hour = per_client_per_hour
        self.daily_total = daily_total
        self._clock = clock
        self._requests: dict[str, deque[datetime]] = {}
        self._day: date = clock().date()
        self._day_count = 0

    def check(self, client: str) -> Decision:
        """Record a question from `client` if it is within both limits.

        Args:
            client: An identifier for the visitor, usually their IP address.

        Returns:
            Whether the question may go ahead and, if not, which limit was hit and how many
            seconds until it may be retried. Refused questions do not count towards any limit.
        """
        now = self._clock()
        if now.date() != self._day:
            self._day = now.date()
            self._day_count = 0

        if self.daily_total and self._day_count >= self.daily_total:
            midnight = datetime.combine(self._day + timedelta(days=1), datetime.min.time(), UTC)
            return Decision(False, "daily", _seconds_until(now, midnight))

        history = self._requests.get(client, deque())
        while history and now - history[0] >= WINDOW:
            history.popleft()
        if self.per_client_per_hour and len(history) >= self.per_client_per_hour:
            return Decision(False, "client", _seconds_until(now, history[0] + WINDOW))

        history.append(now)
        self._requests[client] = history
        self._day_count += 1
        self._forget_idle_clients(now)
        return Decision(True)

    def _forget_idle_clients(self, now: datetime) -> None:
        """Keep memory bounded: drop clients with no question in the last hour."""
        if len(self._requests) <= MAX_TRACKED_CLIENTS:
            return
        idle = [c for c, h in self._requests.items() if not h or now - h[-1] >= WINDOW]
        for client in idle:
            del self._requests[client]


def _seconds_until(now: datetime, then: datetime) -> int:
    return max(1, int((then - now).total_seconds()))
