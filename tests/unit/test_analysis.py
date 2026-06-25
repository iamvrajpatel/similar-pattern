from __future__ import annotations

from pattern_find.application.analysis import ProbabilisticAnalysisService


def test_probability_analysis_uses_retrieved_outcomes() -> None:
    matches = [
        {"payload": {"future_return": 0.02, "maximum_drawdown": -0.01, "maximum_rally": 0.03}},
        {"payload": {"future_return": -0.01, "maximum_drawdown": -0.02, "maximum_rally": 0.01}},
        {"payload": {"future_return": 0.01, "maximum_drawdown": -0.005, "maximum_rally": 0.02}},
    ]

    result = ProbabilisticAnalysisService().analyze(matches)

    assert result["statistics"]["sample_size"] == 3
    assert result["statistics"]["probability_up"] == 2 / 3
    assert "returns" in result["histograms"]

