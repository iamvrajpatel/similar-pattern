from __future__ import annotations

from typing import Any

import pytest

from pattern_find.application.analysis import ProbabilisticAnalysisService
from pattern_find.application.matches import NonOverlappingMatchSelector


def match(window_id: int, start: str, end: str, future_return: float, score: float) -> dict[str, Any]:
    return {
        "window_id": window_id,
        "score": score,
        "payload": {
            "window_start": start,
            "window_end": end,
            "future_return": future_return,
        },
    }


def test_selector_removes_overlapping_historical_windows() -> None:
    matches = [
        match(
            1,
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T01:40:00+00:00",
            0.03,
            1.0,
        ),
        match(
            2,
            "2026-01-01T00:10:00+00:00",
            "2026-01-01T01:50:00+00:00",
            -0.02,
            0.9,
        ),
        match(
            3,
            "2026-01-01T01:45:00+00:00",
            "2026-01-01T03:25:00+00:00",
            0.01,
            0.8,
        ),
    ]

    selected = NonOverlappingMatchSelector().select(matches, limit=10)

    assert [item["window_id"] for item in selected] == [1, 3]


def test_probability_uses_non_overlapping_occurrences_only() -> None:
    matches = [
        match(1, "2026-01-01T00:00:00Z", "2026-01-01T01:40:00Z", 0.03, 1.0),
        match(2, "2026-01-01T00:10:00Z", "2026-01-01T01:50:00Z", -0.02, 0.9),
        match(3, "2026-01-01T01:45:00Z", "2026-01-01T03:25:00Z", 0.01, 0.8),
        match(4, "2026-01-01T03:30:00Z", "2026-01-01T05:10:00Z", -0.01, 0.7),
    ]

    selected = NonOverlappingMatchSelector().select(matches, limit=10)
    result = ProbabilisticAnalysisService().analyze(selected)

    assert result["statistics"]["sample_size"] == 3
    assert result["statistics"]["probability_up"] == 2 / 3


def test_selector_validates_limits() -> None:
    selector = NonOverlappingMatchSelector()

    with pytest.raises(ValueError):
        selector.select([], limit=0)

    with pytest.raises(ValueError):
        selector.candidate_limit(0)
