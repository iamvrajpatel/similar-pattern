from __future__ import annotations

from datetime import UTC, datetime

from pattern_find.infrastructure.binance import datetime_to_ms, ensure_utc


def test_ensure_utc_converts_naive_datetime() -> None:
    value = ensure_utc(datetime(2026, 1, 1, 12, 30))

    assert value.tzinfo is UTC
    assert value.isoformat() == "2026-01-01T12:30:00+00:00"


def test_datetime_to_ms_accepts_naive_and_aware_values() -> None:
    naive = datetime(2026, 1, 1)
    aware = datetime(2026, 1, 1, tzinfo=UTC)

    assert datetime_to_ms(naive) == datetime_to_ms(aware)

