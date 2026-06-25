from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from pattern_find.application.features import FEATURE_COLUMNS, FeatureEngineeringService


def sample_candles(rows: int = 80) -> pd.DataFrame:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    data = []
    for index in range(rows):
        close = 100 + index * 0.2
        data.append(
            {
                "open_time": start + timedelta(hours=index),
                "close_time": start + timedelta(hours=index + 1),
                "open": close - 0.1,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 1000 + index,
            }
        )
    return pd.DataFrame(data)


def test_feature_engineering_outputs_matrix_and_regime() -> None:
    result = FeatureEngineeringService().compute(sample_candles())

    assert set(FEATURE_COLUMNS).issubset(result.frame.columns)
    assert len(result.summary["feature_matrix"]) == 80
    assert result.regime["trend"] in {"bull", "bear", "sideways"}


def test_feature_tensor_is_normalized_shape() -> None:
    service = FeatureEngineeringService()
    result = service.compute(sample_candles())
    tensor = service.build_tensor(result.frame)

    assert tensor.shape == (80, len(FEATURE_COLUMNS))

