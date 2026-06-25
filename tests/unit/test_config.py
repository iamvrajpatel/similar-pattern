from __future__ import annotations

from pattern_find.infrastructure.config import Settings


def test_settings_validate_supported_timeframes() -> None:
    settings = Settings.model_validate(
        {
            "app": {"name": "x", "environment": "test", "log_level": "INFO"},
            "database": {"url": "postgresql+asyncpg://x:y@localhost/db"},
            "qdrant": {"url": "http://localhost:6333", "collection_prefix": "test"},
            "binance": {"base_url": "https://fapi.binance.com"},
            "research": {"symbols": ["BTCUSDT"], "timeframes": ["1m", "1h"]},
            "embedding": {"model": "temporal_cnn", "dimension": 128},
            "similarity": {"metric": "cosine", "top_k": 25},
            "exports": {"folder": "exports"},
            "runtime": {"device": "cpu"},
        }
    )

    assert settings.research.timeframes == ["1m", "1h"]

