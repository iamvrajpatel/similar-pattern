from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from pattern_find.domain.exceptions import ExternalServiceError
from pattern_find.infrastructure.config import BinanceSettings, SUPPORTED_TIMEFRAMES

logger = logging.getLogger(__name__)


def interval_to_milliseconds(interval: str) -> int:
    if interval not in SUPPORTED_TIMEFRAMES:
        raise ValueError(f"Unsupported Binance interval: {interval}")
    return SUPPORTED_TIMEFRAMES[interval] * 1000


def datetime_to_ms(value: datetime) -> int:
    return int(ensure_utc(value).timestamp() * 1000)


def ms_to_datetime(value: int) -> datetime:
    return datetime.fromtimestamp(value / 1000, tz=UTC)


def ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class BinanceFuturesClient:
    """Async Binance USD-M Futures market-data client."""

    def __init__(self, settings: BinanceSettings):
        self.settings = settings
        self._client = httpx.AsyncClient(
            base_url=settings.base_url,
            timeout=settings.request_timeout_seconds,
            headers={"User-Agent": "pattern-find/0.1"},
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "symbol": symbol.upper(),
            "interval": interval,
            "limit": min(limit or self.settings.max_limit, self.settings.max_limit),
        }
        if start_time:
            params["startTime"] = datetime_to_ms(start_time)
        if end_time:
            params["endTime"] = datetime_to_ms(end_time)

        for attempt in range(1, self.settings.max_retries + 1):
            response = await self._client.get("/fapi/v1/klines", params=params)
            if response.status_code in {418, 429}:
                retry_after = float(response.headers.get("Retry-After", self.settings.retry_base_seconds * attempt))
                logger.warning("Binance rate limit hit; sleeping %.2fs", retry_after)
                await asyncio.sleep(retry_after)
                continue
            if response.status_code >= 500:
                await asyncio.sleep(self.settings.retry_base_seconds * attempt)
                continue
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise ExternalServiceError(str(exc)) from exc
            return [self._parse_kline(item) for item in response.json()]

        raise ExternalServiceError(f"Binance request failed after {self.settings.max_retries} retries")

    async def iter_klines(
        self,
        symbol: str,
        interval: str,
        start_time: datetime,
        end_time: datetime | None = None,
    ) -> list[dict[str, Any]]:
        candles: list[dict[str, Any]] = []
        async for batch in self.iter_kline_batches(symbol, interval, start_time, end_time):
            candles.extend(batch)
        return candles

    async def iter_kline_batches(
        self,
        symbol: str,
        interval: str,
        start_time: datetime,
        end_time: datetime | None = None,
    ) -> AsyncIterator[list[dict[str, Any]]]:
        start_time = ensure_utc(start_time)
        end_time = ensure_utc(end_time) if end_time else datetime.now(tz=UTC)
        interval_ms = interval_to_milliseconds(interval)
        limit = min(self.settings.download_persist_batch_size or self.settings.max_limit, self.settings.max_limit)
        cursor = start_time
        while cursor <= end_time:
            batch = await self.fetch_klines(symbol, interval, cursor, end_time, limit)
            if not batch:
                break
            yield batch
            next_open = batch[-1]["open_time"] + timedelta(milliseconds=interval_ms)
            if next_open <= cursor:
                break
            cursor = next_open
            if len(batch) < limit:
                break

    @staticmethod
    def _parse_kline(item: list[Any]) -> dict[str, Any]:
        return {
            "open_time": ms_to_datetime(int(item[0])),
            "open": float(item[1]),
            "high": float(item[2]),
            "low": float(item[3]),
            "close": float(item[4]),
            "volume": float(item[5]),
            "close_time": ms_to_datetime(int(item[6])),
            "quote_volume": float(item[7]),
            "trade_count": int(item[8]),
            "taker_buy_base_volume": float(item[9]),
            "taker_buy_quote_volume": float(item[10]),
        }
