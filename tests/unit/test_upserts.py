from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from pattern_find.infrastructure.database import SyncSessionAdapter
from pattern_find.infrastructure.models import Base, CandleModel, SymbolModel, TimeframeModel
from pattern_find.infrastructure.repositories import CandleRepository


async def test_sqlite_candle_upsert_uses_index_elements() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    sync_session = Session(engine, expire_on_commit=False)
    session = SyncSessionAdapter(sync_session)
    symbol = SymbolModel(name="BTCUSDT")
    timeframe = TimeframeModel(name="15m", seconds=900)
    sync_session.add_all([symbol, timeframe])
    sync_session.flush()
    repo = CandleRepository(session)
    open_time = datetime(2026, 1, 1, tzinfo=UTC)
    row = {
        "open_time": open_time,
        "close_time": open_time + timedelta(minutes=15),
        "open": 1.0,
        "high": 2.0,
        "low": 0.5,
        "close": 1.5,
        "volume": 10.0,
        "quote_volume": 15.0,
        "trade_count": 1,
        "taker_buy_base_volume": 3.0,
        "taker_buy_quote_volume": 4.5,
    }

    assert await repo.upsert_many(symbol.id, timeframe.id, [row]) == 1
    row["close"] = 1.8
    assert await repo.upsert_many(symbol.id, timeframe.id, [row]) == 1

    saved = sync_session.query(CandleModel).one()
    assert saved.close == 1.8

