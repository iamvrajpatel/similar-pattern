from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pattern_find.application.features import FeatureEngineeringService


class SlidingWindowGenerator:
    def __init__(self, feature_service: FeatureEngineeringService):
        self.feature_service = feature_service

    def generate(
        self,
        candles: pd.DataFrame,
        window_size: int,
        future_horizon: int,
    ) -> list[dict[str, Any]]:
        if len(candles) < window_size + future_horizon:
            return []
        ordered = candles.sort_values("open_time").reset_index(drop=True)
        windows: list[dict[str, Any]] = []
        for start_index in range(0, len(ordered) - window_size - future_horizon + 1):
            end_index = start_index + window_size
            future_end_index = end_index + future_horizon
            window_df = ordered.iloc[start_index:end_index].copy()
            future_df = ordered.iloc[end_index:future_end_index].copy()
            feature_result = self.feature_service.compute(window_df)
            outcomes = self._future_outcomes(window_df, future_df)
            windows.append(
                {
                    "window_size": window_size,
                    "future_horizon": future_horizon,
                    "window_start": window_df["open_time"].iloc[0],
                    "window_end": window_df["open_time"].iloc[-1],
                    "future_end": future_df["open_time"].iloc[-1],
                    "features": feature_result.summary,
                    "outcomes": outcomes,
                    "regime": feature_result.regime,
                }
            )
        return windows

    @staticmethod
    def _future_outcomes(window_df: pd.DataFrame, future_df: pd.DataFrame) -> dict[str, Any]:
        anchor = float(window_df["close"].iloc[-1])
        future_close = future_df["close"].astype(float)
        future_high = future_df["high"].astype(float)
        future_low = future_df["low"].astype(float)
        future_returns = (future_close / anchor - 1).replace([np.inf, -np.inf], 0).fillna(0)
        return {
            "future_return": float(future_returns.iloc[-1]),
            "future_returns": [float(value) for value in future_returns.to_numpy()],
            "mfe": float((future_high.max() / anchor) - 1),
            "mae": float((future_low.min() / anchor) - 1),
            "maximum_rally": float(future_returns.max()),
            "maximum_drawdown": float(future_returns.min()),
            "direction": "up" if float(future_returns.iloc[-1]) > 0 else "down",
        }

