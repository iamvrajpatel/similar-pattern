from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


class ProbabilisticAnalysisService:
    def analyze(self, matches: list[dict[str, Any]], run_monte_carlo: bool = False) -> dict[str, Any]:
        returns = np.array(
            [float(match.get("payload", {}).get("future_return", 0.0)) for match in matches],
            dtype=np.float64,
        )
        drawdowns = np.array(
            [float(match.get("payload", {}).get("maximum_drawdown", match.get("payload", {}).get("mae", 0.0))) for match in matches],
            dtype=np.float64,
        )
        rallies = np.array(
            [float(match.get("payload", {}).get("maximum_rally", match.get("payload", {}).get("mfe", 0.0))) for match in matches],
            dtype=np.float64,
        )
        if returns.size == 0:
            return {"statistics": self._empty_statistics(), "histograms": {}, "monte_carlo": None}

        wins = returns[returns > 0]
        losses = returns[returns <= 0]
        std = float(np.std(returns, ddof=1)) if returns.size > 1 else 0.0
        downside = returns[returns < 0]
        downside_std = float(np.std(downside, ddof=1)) if downside.size > 1 else 0.0
        confidence = stats.t.interval(0.95, len(returns) - 1, loc=np.mean(returns), scale=stats.sem(returns)) if len(returns) > 1 else (float(returns[0]), float(returns[0]))
        statistics = {
            "sample_size": int(returns.size),
            "probability_up": float(np.mean(returns > 0)),
            "probability_down": float(np.mean(returns <= 0)),
            "expected_return": float(np.mean(returns)),
            "median_return": float(np.median(returns)),
            "mean_return": float(np.mean(returns)),
            "maximum_drawdown": float(np.min(drawdowns)) if drawdowns.size else 0.0,
            "maximum_rally": float(np.max(rallies)) if rallies.size else 0.0,
            "variance": float(np.var(returns, ddof=1)) if returns.size > 1 else 0.0,
            "standard_deviation": std,
            "sharpe_ratio": float(np.mean(returns) / std) if std > 0 else 0.0,
            "sortino_ratio": float(np.mean(returns) / downside_std) if downside_std > 0 else 0.0,
            "profit_factor": float(wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else float("inf"),
            "win_rate": float(wins.size / returns.size),
            "loss_rate": float(losses.size / returns.size),
            "confidence_interval_95": [float(confidence[0]), float(confidence[1])],
            "expected_value": float(np.mean(returns)),
        }
        histograms = {
            "returns": self._histogram(returns),
            "drawdowns": self._histogram(drawdowns),
            "rallies": self._histogram(rallies),
            "kde": self._kde(returns),
        }
        monte_carlo = self._monte_carlo(returns) if run_monte_carlo else None
        return {"statistics": statistics, "histograms": histograms, "monte_carlo": monte_carlo}

    @staticmethod
    def _empty_statistics() -> dict[str, Any]:
        return {
            "sample_size": 0,
            "probability_up": 0.0,
            "probability_down": 0.0,
            "expected_return": 0.0,
            "median_return": 0.0,
            "mean_return": 0.0,
            "maximum_drawdown": 0.0,
            "maximum_rally": 0.0,
            "variance": 0.0,
            "standard_deviation": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "profit_factor": 0.0,
            "win_rate": 0.0,
            "loss_rate": 0.0,
            "confidence_interval_95": [0.0, 0.0],
            "expected_value": 0.0,
        }

    @staticmethod
    def _histogram(values: np.ndarray) -> dict[str, list[float]]:
        if values.size == 0:
            return {"bins": [], "counts": []}
        counts, edges = np.histogram(values, bins=min(20, max(3, values.size)))
        return {"bins": [float(value) for value in edges.tolist()], "counts": [float(value) for value in counts.tolist()]}

    @staticmethod
    def _kde(values: np.ndarray) -> dict[str, list[float]]:
        if values.size < 2 or np.std(values) == 0:
            return {"x": [float(value) for value in values.tolist()], "y": [1.0 for _ in values]}
        kde = stats.gaussian_kde(values)
        xs = np.linspace(values.min(), values.max(), 100)
        return {"x": [float(value) for value in xs], "y": [float(value) for value in kde(xs)]}

    @staticmethod
    def _monte_carlo(values: np.ndarray, paths: int = 500, steps: int = 20) -> dict[str, Any]:
        rng = np.random.default_rng(42)
        sampled = rng.choice(values, size=(paths, steps), replace=True)
        terminal = sampled.sum(axis=1)
        return {
            "paths": paths,
            "steps": steps,
            "terminal_mean": float(np.mean(terminal)),
            "terminal_p05": float(np.quantile(terminal, 0.05)),
            "terminal_p95": float(np.quantile(terminal, 0.95)),
        }

