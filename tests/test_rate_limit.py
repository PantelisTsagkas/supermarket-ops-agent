from datetime import UTC, datetime, timedelta

from ops_agent.rate_limit import RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


def test_client_is_limited_per_hour_then_allowed_again() -> None:
    clock = FakeClock()
    limiter = RateLimiter(per_client_per_hour=2, daily_total=100, clock=clock)

    assert limiter.check("1.1.1.1").allowed
    assert limiter.check("1.1.1.1").allowed
    blocked = limiter.check("1.1.1.1")
    assert not blocked.allowed
    assert blocked.retry_after_seconds == 3600

    # Another visitor is not affected.
    assert limiter.check("2.2.2.2").allowed

    clock.advance(minutes=61)
    assert limiter.check("1.1.1.1").allowed


def test_daily_total_caps_everyone_and_resets_at_midnight_utc() -> None:
    clock = FakeClock()
    limiter = RateLimiter(per_client_per_hour=100, daily_total=3, clock=clock)

    for client in ["a", "b", "c"]:
        assert limiter.check(client).allowed
    blocked = limiter.check("d")
    assert not blocked.allowed
    assert blocked.reason == "daily"
    assert blocked.retry_after_seconds == 14 * 3600  # 10:00 -> midnight

    clock.advance(hours=14)
    assert limiter.check("d").allowed


def test_blocked_requests_do_not_use_up_quota() -> None:
    clock = FakeClock()
    limiter = RateLimiter(per_client_per_hour=1, daily_total=2, clock=clock)

    assert limiter.check("a").allowed
    for _ in range(5):
        assert not limiter.check("a").allowed
    # The daily budget only counted the one allowed question.
    assert limiter.check("b").allowed


def test_zero_disables_a_limit() -> None:
    limiter = RateLimiter(per_client_per_hour=0, daily_total=0, clock=FakeClock())
    assert all(limiter.check("a").allowed for _ in range(50))
