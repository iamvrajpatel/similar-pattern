from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from pattern_find.api.schemas import DownloadRequest, GenerateWindowsRequest, SearchRequest


def test_download_request_normalizes_symbol() -> None:
    request = DownloadRequest(symbol="btcusdt", timeframe="15m")

    assert request.symbol == "BTCUSDT"


def test_download_request_rejects_invalid_timeframe() -> None:
    with pytest.raises(ValidationError):
        DownloadRequest(symbol="BTCUSDT", timeframe="2m")


def test_download_request_rejects_invalid_date_range() -> None:
    with pytest.raises(ValidationError):
        DownloadRequest(
            symbol="BTCUSDT",
            timeframe="15m",
            start=datetime(2026, 1, 2),
            end=datetime(2026, 1, 1),
        )


def test_history_request_rejects_unsupported_window_size() -> None:
    with pytest.raises(ValidationError):
        GenerateWindowsRequest(symbol="BTCUSDT", timeframe="15m", window_size=65, future_horizon=20)


def test_history_request_rejects_unsupported_future_horizon() -> None:
    with pytest.raises(ValidationError):
        GenerateWindowsRequest(symbol="BTCUSDT", timeframe="15m", window_size=64, future_horizon=21)


def test_search_request_rejects_unsupported_top_k() -> None:
    with pytest.raises(ValidationError):
        SearchRequest(symbol="BTCUSDT", timeframe="15m", top_k=33)

