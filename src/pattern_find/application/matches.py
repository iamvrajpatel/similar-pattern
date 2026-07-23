from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True)
class MatchWindow:
    start: datetime
    end: datetime

    def overlaps(self, other: "MatchWindow") -> bool:
        return self.start <= other.end and other.start <= self.end


class NonOverlappingMatchSelector:
    def __init__(self, fetch_multiplier: int = 5):
        if fetch_multiplier < 1:
            raise ValueError("fetch_multiplier must be positive")
        self.fetch_multiplier = fetch_multiplier

    def candidate_limit(self, requested_limit: int) -> int:
        if requested_limit < 1:
            raise ValueError("requested_limit must be positive")
        return requested_limit * self.fetch_multiplier

    def select(self, matches: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be positive")

        selected: list[dict[str, Any]] = []
        selected_windows: list[MatchWindow] = []
        for match in matches:
            window = self._match_window(match)
            has_overlap = window is not None and any(
                window.overlaps(existing) for existing in selected_windows
            )
            if has_overlap:
                continue
            selected.append(match)
            if window is not None:
                selected_windows.append(window)
            if len(selected) == limit:
                break
        return selected

    def _match_window(self, match: dict[str, Any]) -> MatchWindow | None:
        payload = match.get("payload") or {}
        start = self._parse_datetime(payload.get("window_start"))
        end = self._parse_datetime(payload.get("window_end"))
        if start is None or end is None:
            return None
        if end < start:
            return None
        return MatchWindow(start=start, end=end)

    @staticmethod
    def _parse_datetime(value: Any) -> datetime | None:
        if isinstance(value, datetime):
            return value
        if not isinstance(value, str) or not value:
            return None
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed
        return parsed.astimezone(UTC).replace(tzinfo=None)
