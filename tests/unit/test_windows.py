from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from pattern_find.application.pipeline import WindowPipeline
from pattern_find.application.features import FeatureEngineeringService
from pattern_find.application.windows import SlidingWindowGenerator
from pattern_find.infrastructure.database import SyncSessionAdapter
from pattern_find.infrastructure.models import Base, CandleModel, SymbolModel, TimeframeModel, WindowModel
from tests.unit.test_features import sample_candles


def test_window_generator_computes_future_outcomes() -> None:
    generator = SlidingWindowGenerator(FeatureEngineeringService())
    windows = generator.generate(sample_candles(100), window_size=32, future_horizon=5)

    assert len(windows) == 64
    assert "future_return" in windows[0]["outcomes"]
    assert "mfe" in windows[0]["outcomes"]
    assert "mae" in windows[0]["outcomes"]


async def test_window_pipeline_chunked_generation_matches_full_generator() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    sync_session = Session(engine, expire_on_commit=False)
    session = SyncSessionAdapter(sync_session)
    symbol = SymbolModel(name="BTCUSDT")
    timeframe = TimeframeModel(name="1h", seconds=3600)
    sync_session.add_all([symbol, timeframe])
    sync_session.flush()
    candles = sample_candles(30)
    for row in candles.to_dict("records"):
        sync_session.add(
            CandleModel(
                symbol_id=symbol.id,
                timeframe_id=timeframe.id,
                open_time=row["open_time"],
                close_time=row["close_time"],
                open=row["open"],
                high=row["high"],
                low=row["low"],
                close=row["close"],
                volume=row["volume"],
            )
        )
    sync_session.flush()
    full_windows = SlidingWindowGenerator(FeatureEngineeringService()).generate(
        candles,
        window_size=8,
        future_horizon=3,
    )

    result = await WindowPipeline(FeatureEngineeringService(), candle_chunk_size=10).generate(
        session,
        "BTCUSDT",
        "1h",
        window_size=8,
        future_horizon=3,
    )
    saved_starts = [
        row.window_start.replace(tzinfo=candles["open_time"].iloc[0].tzinfo)
        for row in sync_session.query(WindowModel).order_by(WindowModel.window_start)
    ]

    assert result["windows"] == len(full_windows)
    assert len(saved_starts) == len(set(saved_starts))
    assert saved_starts == [window["window_start"] for window in full_windows]
