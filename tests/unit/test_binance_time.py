from __future__ import annotations

from datetime import UTC, datetime, timedelta

from typing import Any

from pattern_find.infrastructure.binance import BinanceFuturesClient, datetime_to_ms, ensure_utc
from pattern_find.infrastructure.config import BinanceSettings


def test_ensure_utc_converts_naive_datetime() -> None:
    value = ensure_utc(datetime(2026, 1, 1, 12, 30))

    assert value.tzinfo is UTC
    assert value.isoformat() == "2026-01-01T12:30:00+00:00"


def test_datetime_to_ms_accepts_naive_and_aware_values() -> None:
    naive = datetime(2026, 1, 1)
    aware = datetime(2026, 1, 1, tzinfo=UTC)

    assert datetime_to_ms(naive) == datetime_to_ms(aware)


class FakeBinanceClient(BinanceFuturesClient):
    def __init__(self, candles: list[dict[str, Any]]):
        self.settings = BinanceSettings(download_persist_batch_size=2, max_limit=2)
        self.candles = candles

    async def close(self) -> None:
        return None

    async def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        selected = [
            candle
            for candle in self.candles
            if (start_time is None or candle["open_time"] >= start_time)
            and (end_time is None or candle["open_time"] <= end_time)
        ]
        return selected[: limit or self.settings.max_limit]


async def test_iter_kline_batches_streams_pages_and_compatibility_list() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    candles = [{"open_time": start + timedelta(minutes=index)} for index in range(5)]
    client = FakeBinanceClient(candles)

    batches = [
        batch
        async for batch in client.iter_kline_batches(
            "BTCUSDT",
            "1m",
            start,
            start + timedelta(minutes=4),
        )
    ]
    combined = await client.iter_klines("BTCUSDT", "1m", start, start + timedelta(minutes=4))

    assert [len(batch) for batch in batches] == [2, 2, 1]
    assert combined == candles
