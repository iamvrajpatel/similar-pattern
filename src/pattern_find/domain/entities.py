from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class Candle:
    symbol: str
    timeframe: str
    open_time: datetime
    close_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float = 0.0
    trade_count: int = 0
    taker_buy_base_volume: float = 0.0
    taker_buy_quote_volume: float = 0.0


@dataclass(frozen=True)
class WindowRecord:
    symbol: str
    timeframe: str
    window_size: int
    future_horizon: int
    window_start: datetime
    window_end: datetime
    future_end: datetime
    features: dict[str, Any]
    outcomes: dict[str, Any]
    regime: dict[str, Any]


@dataclass(frozen=True)
class SearchMatch:
    point_id: str
    window_id: int | None
    score: float
    payload: dict[str, Any]

