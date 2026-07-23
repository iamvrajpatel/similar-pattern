from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from pattern_find.application.pipeline import ForecastPipeline
from pattern_find.infrastructure.database import SyncSessionAdapter
from pattern_find.infrastructure.models import Base, CandleModel, SymbolModel, TimeframeModel
from pattern_find.infrastructure.repositories import CandleRepository


async def test_latest_candles_return_chronological_window() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    sync_session = Session(engine, expire_on_commit=False)
    session = SyncSessionAdapter(sync_session)
    symbol = SymbolModel(name="BTCUSDT")
    timeframe = TimeframeModel(name="15m", seconds=900)
    sync_session.add_all([symbol, timeframe])
    sync_session.flush()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    for index in range(5):
        sync_session.add(
            CandleModel(
                symbol_id=symbol.id,
                timeframe_id=timeframe.id,
                open_time=start + timedelta(minutes=15 * index),
                close_time=start + timedelta(minutes=15 * (index + 1)),
                open=100 + index,
                high=101 + index,
                low=99 + index,
                close=100.5 + index,
                volume=10,
            )
        )
    sync_session.flush()

    candles = await CandleRepository(session).list_latest(symbol.id, timeframe.id, 3)

    assert [candle.close for candle in candles] == [102.5, 103.5, 104.5]


def test_forecast_metrics_convert_percent_to_points() -> None:
    statistics = {
        "probability_up": 0.7,
        "probability_down": 0.3,
        "expected_return": 0.02,
        "median_return": 0.01,
        "confidence_interval_95": [-0.01, 0.03],
    }
    results = [
        {"payload": {"maximum_rally": 0.04, "maximum_drawdown": -0.01}},
        {"payload": {"maximum_rally": 0.02, "maximum_drawdown": -0.03}},
    ]

    forecast = ForecastPipeline._forecast_metrics(statistics, results, current_close=1000)

    assert forecast["direction_bias"] == "up"
    assert forecast["expected_move_points"] == 20
    assert forecast["expected_upside_points"] == 30
    assert forecast["expected_downside_points"] == 20
    assert forecast["expected_risk_reward"] == 1.5


def test_forecast_metrics_handles_zero_downside() -> None:
    statistics = {"probability_up": 0.5, "probability_down": 0.5, "expected_return": 0.0}
    results = [{"payload": {"maximum_rally": 0.02, "maximum_drawdown": 0.0}}]

    forecast = ForecastPipeline._forecast_metrics(statistics, results, current_close=1000)

    assert forecast["direction_bias"] == "neutral"
    assert forecast["expected_risk_reward"] is None

