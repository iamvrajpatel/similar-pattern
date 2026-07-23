from __future__ import annotations

from datetime import datetime
from math import isfinite
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from pattern_find.infrastructure.binance import ensure_utc
from pattern_find.infrastructure.config import SUPPORTED_TIMEFRAMES


SUPPORTED_WINDOW_SIZES = {32, 64, 96, 128, 256}
SUPPORTED_FUTURE_HORIZONS = {5, 10, 20, 50, 100}
SUPPORTED_TOP_K = {10, 25, 50, 100, 500}
SUPPORTED_EMBEDDING_MODELS = {"temporal_cnn"}
CLEANUP_TARGETS = {
    "candles",
    "windows",
    "embeddings",
    "vectors",
    "images",
    "searches",
    "analyses",
    "sessions",
    "research",
    "all",
}

CleanupTarget = Literal[
    "candles",
    "windows",
    "embeddings",
    "vectors",
    "images",
    "searches",
    "analyses",
    "sessions",
    "research",
    "all",
]


class StrictApiModel(BaseModel):
    @field_validator("symbol", mode="before", check_fields=False)
    @classmethod
    def normalize_symbol(cls, value: Any) -> Any:
        if value is None:
            return value
        symbol = str(value).strip().upper()
        if not symbol:
            raise ValueError("symbol is required")
        if not symbol.isalnum():
            raise ValueError("symbol must contain only letters and numbers")
        return symbol

    @field_validator("timeframe", mode="before", check_fields=False)
    @classmethod
    def validate_timeframe(cls, value: Any) -> Any:
        if value is None:
            return value
        timeframe = str(value).strip()
        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        return timeframe

    @field_validator("window_size", mode="before", check_fields=False)
    @classmethod
    def validate_window_size(cls, value: Any) -> Any:
        if value is None:
            return value
        parsed = int(value)
        if parsed not in SUPPORTED_WINDOW_SIZES:
            raise ValueError(f"window_size must be one of {sorted(SUPPORTED_WINDOW_SIZES)}")
        return parsed

    @field_validator("future_horizon", mode="before", check_fields=False)
    @classmethod
    def validate_future_horizon(cls, value: Any) -> Any:
        if value is None:
            return value
        parsed = int(value)
        if parsed not in SUPPORTED_FUTURE_HORIZONS:
            raise ValueError(f"future_horizon must be one of {sorted(SUPPORTED_FUTURE_HORIZONS)}")
        return parsed

    @field_validator("model", "embedding_model", mode="before", check_fields=False)
    @classmethod
    def validate_embedding_model(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        model = str(value).strip()
        if model not in SUPPORTED_EMBEDDING_MODELS:
            raise ValueError(f"model must be one of {sorted(SUPPORTED_EMBEDDING_MODELS)}")
        return model


class DownloadRequest(StrictApiModel):
    symbol: str
    timeframe: str
    start: datetime | None = None
    end: datetime | None = None
    incremental: bool = False

    @model_validator(mode="after")
    def validate_range(self) -> "DownloadRequest":
        if self.start and self.end and ensure_utc(self.end) <= ensure_utc(self.start):
            raise ValueError("end must be after start")
        return self


class GenerateWindowsRequest(StrictApiModel):
    symbol: str
    timeframe: str
    window_size: int = 64
    future_horizon: int = 20


class EmbedRequest(StrictApiModel):
    symbol: str | None = None
    timeframe: str | None = None
    model: str | None = None
    metric: Literal["cosine", "euclidean", "inner_product"] | None = None
    batch_size: int = Field(default=256, ge=1, le=5000)


class SearchRequest(StrictApiModel):
    symbol: str
    timeframe: str
    window_size: int = 64
    future_horizon: int = 20
    embedding_model: str | None = None
    distance_metric: Literal["cosine", "euclidean", "inner_product"] | None = None
    top_k: int = Field(default=25, ge=1, le=500)
    min_similarity: float | None = None
    regime_filter: dict[str, str] | None = None

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, value: int) -> int:
        if value not in SUPPORTED_TOP_K:
            raise ValueError(f"top_k must be one of {sorted(SUPPORTED_TOP_K)}")
        return value

    @field_validator("min_similarity")
    @classmethod
    def validate_min_similarity(cls, value: float | None) -> float | None:
        if value is not None and not isfinite(value):
            raise ValueError("min_similarity must be a finite number")
        return value


class ForecastRequest(SearchRequest):
    pass


class AnalyzeRequest(StrictApiModel):
    matches: list[dict[str, Any]]
    search_result_id: int | None = None
    monte_carlo: bool = False


class ExportRequest(StrictApiModel):
    symbol: str
    timeframe: str
    current_window_id: int = Field(gt=0)
    historical_window_id: int = Field(gt=0)
    pattern_number: int = Field(default=1, gt=0)
    similarity_score: float | None = None
    future_return: float | None = None
    search_result_id: int | None = None


class CleanupRequest(BaseModel):
    target: CleanupTarget
    confirm: str
    delete_files: bool = True
    delete_qdrant: bool = True

    @field_validator("confirm")
    @classmethod
    def validate_confirm(cls, value: str) -> str:
        if value != "DELETE":
            raise ValueError('confirm must equal "DELETE"')
        return value


class ApiResponse(BaseModel):
    data: Any
