from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "return",
    "log_return",
    "normalized_close",
    "normalized_open",
    "normalized_high",
    "normalized_low",
    "rolling_mean",
    "rolling_std",
    "atr",
    "rsi",
    "macd",
    "macd_signal",
    "ema_12",
    "ema_26",
    "ema_slope",
    "sma_20",
    "vwap_distance",
    "momentum",
    "roc",
    "bb_position",
    "adx",
    "cci",
    "stochastic_k",
    "volume_change",
    "volume_zscore",
    "realized_volatility",
    "trend_strength",
    "support_distance",
    "resistance_distance",
    "body_ratio",
    "upper_shadow_ratio",
    "lower_shadow_ratio",
]


@dataclass(frozen=True)
class FeatureResult:
    frame: pd.DataFrame
    summary: dict[str, Any]
    regime: dict[str, str]


class FeatureEngineeringService:
    """Computes modular technical-analysis features for OHLCV windows."""

    def compute(self, candles: pd.DataFrame) -> FeatureResult:
        if candles.empty:
            raise ValueError("Cannot engineer features for an empty candle frame")
        df = candles.copy().sort_values("open_time").reset_index(drop=True)
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        open_ = df["open"].astype(float)
        volume = df["volume"].astype(float)

        df["return"] = close.pct_change().fillna(0)
        df["log_return"] = np.log(close / close.shift(1)).replace([np.inf, -np.inf], 0).fillna(0)
        base_close = close.iloc[0] if close.iloc[0] else 1.0
        for column in ["open", "high", "low", "close"]:
            df[f"normalized_{column}"] = df[column].astype(float) / base_close - 1

        df["rolling_mean"] = close.rolling(20, min_periods=1).mean()
        df["rolling_std"] = close.rolling(20, min_periods=1).std(ddof=0).fillna(0)
        df["atr"] = self._atr(high, low, close)
        df["rsi"] = self._rsi(close)
        macd, signal = self._macd(close)
        df["macd"] = macd
        df["macd_signal"] = signal
        df["ema_12"] = close.ewm(span=12, adjust=False).mean()
        df["ema_26"] = close.ewm(span=26, adjust=False).mean()
        df["ema_slope"] = df["ema_12"].pct_change(3).fillna(0)
        df["sma_20"] = close.rolling(20, min_periods=1).mean()
        vwap = (close * volume).cumsum() / volume.replace(0, np.nan).cumsum()
        df["vwap_distance"] = (close / vwap.replace(0, np.nan) - 1).replace([np.inf, -np.inf], 0).fillna(0)
        df["momentum"] = close - close.shift(10)
        df["roc"] = close.pct_change(10).replace([np.inf, -np.inf], 0).fillna(0)
        bb_mid = close.rolling(20, min_periods=1).mean()
        bb_std = close.rolling(20, min_periods=1).std(ddof=0).replace(0, np.nan)
        df["bb_position"] = ((close - bb_mid) / (2 * bb_std)).replace([np.inf, -np.inf], 0).fillna(0)
        df["adx"] = self._adx(high, low, close)
        typical = (high + low + close) / 3
        mean_dev = (typical - typical.rolling(20, min_periods=1).mean()).abs().rolling(20, min_periods=1).mean()
        df["cci"] = ((typical - typical.rolling(20, min_periods=1).mean()) / (0.015 * mean_dev.replace(0, np.nan))).fillna(0)
        low_min = low.rolling(14, min_periods=1).min()
        high_max = high.rolling(14, min_periods=1).max()
        df["stochastic_k"] = (100 * (close - low_min) / (high_max - low_min).replace(0, np.nan)).fillna(50)
        df["volume_change"] = volume.pct_change().replace([np.inf, -np.inf], 0).fillna(0)
        df["volume_zscore"] = ((volume - volume.rolling(20, min_periods=1).mean()) / volume.rolling(20, min_periods=1).std(ddof=0).replace(0, np.nan)).fillna(0)
        df["realized_volatility"] = df["log_return"].rolling(20, min_periods=1).std(ddof=0).fillna(0)
        df["trend_strength"] = (df["ema_12"] / df["ema_26"].replace(0, np.nan) - 1).fillna(0)
        support = low.rolling(20, min_periods=1).min()
        resistance = high.rolling(20, min_periods=1).max()
        df["support_distance"] = (close / support.replace(0, np.nan) - 1).fillna(0)
        df["resistance_distance"] = (close / resistance.replace(0, np.nan) - 1).fillna(0)
        candle_range = (high - low).replace(0, np.nan)
        df["body_ratio"] = ((close - open_).abs() / candle_range).fillna(0)
        df["upper_shadow_ratio"] = ((high - np.maximum(open_, close)) / candle_range).fillna(0)
        df["lower_shadow_ratio"] = ((np.minimum(open_, close) - low) / candle_range).fillna(0)
        df["swing_high"] = (high == high.rolling(5, center=True, min_periods=1).max()).astype(int)
        df["swing_low"] = (low == low.rolling(5, center=True, min_periods=1).min()).astype(int)

        df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].replace([np.inf, -np.inf], 0).fillna(0)
        summary = self.summarize(df)
        return FeatureResult(frame=df, summary=summary, regime=self.classify_regime(summary))

    def build_tensor(self, features: pd.DataFrame) -> np.ndarray:
        matrix = features[FEATURE_COLUMNS].astype(float).to_numpy(dtype=np.float32)
        means = matrix.mean(axis=0, keepdims=True)
        stds = matrix.std(axis=0, keepdims=True)
        return (matrix - means) / np.where(stds == 0, 1, stds)

    @staticmethod
    def summarize(df: pd.DataFrame) -> dict[str, Any]:
        latest = df.iloc[-1]
        return {
            "volatility": float(df["realized_volatility"].iloc[-1]),
            "atr": float(latest["atr"]),
            "rsi": float(latest["rsi"]),
            "macd": float(latest["macd"]),
            "ema_slope": float(latest["ema_slope"]),
            "vwap_distance": float(latest["vwap_distance"]),
            "trend_strength": float(latest["trend_strength"]),
            "volume_profile": {
                "zscore": float(latest["volume_zscore"]),
                "change": float(latest["volume_change"]),
            },
            "market_structure": {
                "swing_highs": int(df["swing_high"].sum()),
                "swing_lows": int(df["swing_low"].sum()),
            },
            "feature_columns": FEATURE_COLUMNS,
            "feature_matrix": df[FEATURE_COLUMNS].round(8).values.tolist(),
        }

    @staticmethod
    def classify_regime(summary: dict[str, Any]) -> dict[str, str]:
        trend_strength = float(summary["trend_strength"])
        volatility = float(summary["volatility"])
        volume_z = float(summary["volume_profile"]["zscore"])
        if trend_strength > 0.003:
            trend = "bull"
        elif trend_strength < -0.003:
            trend = "bear"
        else:
            trend = "sideways"
        return {
            "trend": trend,
            "volatility": "high_volatility" if volatility > 0.01 else "low_volatility",
            "volume": "high_volume" if volume_z > 1 else "low_volume",
            "trend_strength": "strong_trend" if abs(trend_strength) > 0.006 else "weak_trend",
        }

    @staticmethod
    def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        previous_close = close.shift(1)
        true_range = pd.concat(
            [(high - low), (high - previous_close).abs(), (low - previous_close).abs()],
            axis=1,
        ).max(axis=1)
        return true_range.rolling(period, min_periods=1).mean().fillna(0)

    @staticmethod
    def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
        delta = close.diff().fillna(0)
        gain = delta.clip(lower=0).rolling(period, min_periods=1).mean()
        loss = (-delta.clip(upper=0)).rolling(period, min_periods=1).mean()
        rs = gain / loss.replace(0, np.nan)
        return (100 - (100 / (1 + rs))).fillna(50)

    @staticmethod
    def _macd(close: pd.Series) -> tuple[pd.Series, pd.Series]:
        fast = close.ewm(span=12, adjust=False).mean()
        slow = close.ewm(span=26, adjust=False).mean()
        macd = fast - slow
        signal = macd.ewm(span=9, adjust=False).mean()
        return macd.fillna(0), signal.fillna(0)

    @staticmethod
    def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        atr = FeatureEngineeringService._atr(high, low, close, period).replace(0, np.nan)
        plus_di = 100 * plus_dm.rolling(period, min_periods=1).mean() / atr
        minus_di = 100 * minus_dm.rolling(period, min_periods=1).mean() / atr
        dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
        return dx.rolling(period, min_periods=1).mean().fillna(0)

