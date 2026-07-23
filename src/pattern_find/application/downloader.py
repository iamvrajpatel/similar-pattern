from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from pattern_find.infrastructure.binance import BinanceFuturesClient, ensure_utc, interval_to_milliseconds
from pattern_find.infrastructure.repositories import CandleRepository, ReferenceRepository

logger = logging.getLogger(__name__)


class HistoricalDownloader:
    def __init__(self, client: BinanceFuturesClient):
        self.client = client

    async def download(
        self,
        session: AsyncSession,
        symbol_name: str,
        timeframe_name: str,
        start: datetime,
        end: datetime | None = None,
    ) -> dict[str, object]:
        reference_repo = ReferenceRepository(session)
        candle_repo = CandleRepository(session)
        symbol = await reference_repo.get_or_create_symbol(symbol_name.upper())
        timeframe = await reference_repo.get_or_create_timeframe(timeframe_name)
        start = ensure_utc(start)
        end = ensure_utc(end) if end else datetime.now(tz=UTC)
        inserted = 0
        async for batch in self.client.iter_kline_batches(symbol.name, timeframe.name, start, end):
            inserted += await candle_repo.upsert_many(symbol.id, timeframe.id, batch)
            await session.flush()
        gaps = await candle_repo.detect_gaps(symbol.id, timeframe.id, timeframe.seconds)
        logger.info("downloaded %s %s candles=%s gaps=%s", symbol.name, timeframe.name, inserted, len(gaps))
        return {"symbol": symbol.name, "timeframe": timeframe.name, "candles": inserted, "gaps": gaps}

    async def incremental(
        self,
        session: AsyncSession,
        symbol_name: str,
        timeframe_name: str,
    ) -> dict[str, object]:
        reference_repo = ReferenceRepository(session)
        candle_repo = CandleRepository(session)
        symbol = await reference_repo.get_or_create_symbol(symbol_name.upper())
        timeframe = await reference_repo.get_or_create_timeframe(timeframe_name)
        _, latest = await candle_repo.range_bounds(symbol.id, timeframe.id)
        interval_ms = interval_to_milliseconds(timeframe.name)
        start = (latest + timedelta(milliseconds=interval_ms)) if latest else datetime.now(tz=UTC) - timedelta(days=30)
        return await self.download(session, symbol.name, timeframe.name, start)
