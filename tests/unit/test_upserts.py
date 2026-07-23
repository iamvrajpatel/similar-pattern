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


async def test_sqlite_candle_upsert_chunks_large_batches() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    sync_session = Session(engine, expire_on_commit=False)
    session = SyncSessionAdapter(sync_session)
    symbol = SymbolModel(name="BTCUSDT")
    timeframe = TimeframeModel(name="5m", seconds=300)
    sync_session.add_all([symbol, timeframe])
    sync_session.flush()
    repo = CandleRepository(session)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    for index in range(200):
        open_time = start + timedelta(minutes=5 * index)
        rows.append(
            {
                "open_time": open_time,
                "close_time": open_time + timedelta(minutes=5) - timedelta(milliseconds=1),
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
        )

    assert await repo.upsert_many(symbol.id, timeframe.id, rows) == 200
    assert sync_session.query(CandleModel).count() == 200


async def test_candle_chunk_reader_uses_seek_pagination() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    sync_session = Session(engine, expire_on_commit=False)
    session = SyncSessionAdapter(sync_session)
    symbol = SymbolModel(name="BTCUSDT")
    timeframe = TimeframeModel(name="5m", seconds=300)
    sync_session.add_all([symbol, timeframe])
    sync_session.flush()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    for index in range(5):
        open_time = start + timedelta(minutes=5 * index)
        sync_session.add(
            CandleModel(
                symbol_id=symbol.id,
                timeframe_id=timeframe.id,
                open_time=open_time,
                close_time=open_time + timedelta(minutes=5) - timedelta(milliseconds=1),
                open=1.0,
                high=2.0,
                low=0.5,
                close=1.5,
                volume=10.0,
            )
        )
    sync_session.flush()

    chunks = [
        [candle.open_time for candle in chunk]
        async for chunk in CandleRepository(session).iter_for_range_chunks(symbol.id, timeframe.id, 2)
    ]

    assert [len(chunk) for chunk in chunks] == [2, 2, 1]
    assert [item.replace(tzinfo=UTC) for chunk in chunks for item in chunk] == [
        start + timedelta(minutes=5 * index) for index in range(5)
    ]
