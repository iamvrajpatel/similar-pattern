from __future__ import annotations

from pattern_find.application.features import FeatureEngineeringService
from pattern_find.application.windows import SlidingWindowGenerator
from tests.unit.test_features import sample_candles


def test_window_generator_computes_future_outcomes() -> None:
    generator = SlidingWindowGenerator(FeatureEngineeringService())
    windows = generator.generate(sample_candles(100), window_size=32, future_horizon=5)

    assert len(windows) == 64
    assert "future_return" in windows[0]["outcomes"]
    assert "mfe" in windows[0]["outcomes"]
    assert "mae" in windows[0]["outcomes"]

