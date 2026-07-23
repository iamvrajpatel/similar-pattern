from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


SUPPORTED_TIMEFRAMES: dict[str, int] = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "6h": 21600,
    "8h": 28800,
    "12h": 43200,
    "1d": 86400,
    "3d": 259200,
    "1w": 604800,
}


class AppSettings(BaseModel):
    name: str = "Pattern Find"
    environment: str = "development"
    log_level: str = "INFO"


class DatabaseSettings(BaseModel):
    url: str


class QdrantSettings(BaseModel):
    url: str = "http://localhost:6333"
    collection_prefix: str = "pattern_find"
    timeout_seconds: int = 3


class BinanceSettings(BaseModel):
    base_url: str = "https://fapi.binance.com"
    request_timeout_seconds: float = 20
    max_limit: int = 1500
    download_persist_batch_size: int | None = None
    max_retries: int = 5
    retry_base_seconds: float = 0.5

    @field_validator("max_limit")
    @classmethod
    def validate_binance_limit(cls, value: int) -> int:
        if value < 1 or value > 1500:
            raise ValueError("Binance futures kline limit must be between 1 and 1500")
        return value

    @field_validator("download_persist_batch_size")
    @classmethod
    def validate_download_persist_batch_size(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("download_persist_batch_size must be positive")
        return value


class ResearchSettings(BaseModel):
    symbols: list[str] = Field(default_factory=lambda: ["BTCUSDT"])
    timeframes: list[str] = Field(default_factory=lambda: ["1h"])
    window_sizes: list[int] = Field(default_factory=lambda: [64])
    future_horizons: list[int] = Field(default_factory=lambda: [20])
    default_symbol: str = "BTCUSDT"
    default_timeframe: str = "1h"
    window_candle_chunk_size: int = 5000

    @field_validator("timeframes")
    @classmethod
    def validate_timeframes(cls, values: list[str]) -> list[str]:
        unsupported = sorted(set(values) - set(SUPPORTED_TIMEFRAMES))
        if unsupported:
            raise ValueError(f"Unsupported Binance intervals: {unsupported}")
        return values

    @field_validator("window_candle_chunk_size")
    @classmethod
    def validate_window_candle_chunk_size(cls, value: int) -> int:
        if value < 1:
            raise ValueError("window_candle_chunk_size must be positive")
        return value


class EmbeddingSettings(BaseModel):
    model: str = "temporal_cnn"
    dimension: int = 128
    batch_size: int = 256
    checkpoint_path: str | None = None


class SimilaritySettings(BaseModel):
    metric: Literal["cosine", "euclidean", "inner_product"] = "cosine"
    top_k: int = 25
    min_similarity: float | None = None


class ExportSettings(BaseModel):
    folder: str = "exports"
    image_width: int = 1600
    image_height: int = 1000


class RuntimeSettings(BaseModel):
    device: str = "cpu"
    thread_count: int = 4
    use_gpu: bool = False


class Settings(BaseModel):
    app: AppSettings
    database: DatabaseSettings
    qdrant: QdrantSettings
    binance: BinanceSettings
    research: ResearchSettings
    embedding: EmbeddingSettings
    similarity: SimilaritySettings
    exports: ExportSettings
    runtime: RuntimeSettings


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    settings_path = Path(os.environ.get("PATTERN_FIND_SETTINGS", "settings.yaml"))
    if not settings_path.exists():
        raise FileNotFoundError(f"Settings file not found: {settings_path}")
    with settings_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    return Settings.model_validate(payload)
