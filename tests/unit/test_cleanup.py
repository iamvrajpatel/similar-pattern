from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from pattern_find.api.schemas import CleanupRequest
from pattern_find.application.cleanup import CleanupService
from pattern_find.domain.exceptions import ValidationError
from pattern_find.infrastructure.database import SyncSessionAdapter
from pattern_find.infrastructure.models import (
    AnalysisResultModel,
    Base,
    CandleModel,
    EmbeddingModel,
    ExportedImageModel,
    ResearchSessionModel,
    SimilaritySearchResultModel,
    SymbolModel,
    TimeframeModel,
    WindowModel,
)


class FakeVectorStore:
    async def delete_prefixed_collections(self) -> list[str]:
        return []


def test_cleanup_request_requires_delete_confirmation() -> None:
    with pytest.raises(PydanticValidationError):
        CleanupRequest(target="images", confirm="delete")


def test_cleanup_refuses_image_paths_outside_export_folder(tmp_path) -> None:
    settings = SimpleNamespace(exports=SimpleNamespace(folder=str(tmp_path / "exports")))
    service = CleanupService(settings, FakeVectorStore())  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        service.safe_export_path(str(tmp_path / "outside.png"))


async def test_cleanup_deletes_sqlite_children_before_candles() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    sync_session = Session(engine, expire_on_commit=False)
    session = SyncSessionAdapter(sync_session)
    settings = SimpleNamespace(exports=SimpleNamespace(folder="exports"))
    service = CleanupService(settings, FakeVectorStore())  # type: ignore[arg-type]
    symbol = SymbolModel(name="BTCUSDT")
    timeframe = TimeframeModel(name="15m", seconds=900)
    sync_session.add_all([symbol, timeframe])
    sync_session.flush()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    candle = CandleModel(
        symbol_id=symbol.id,
        timeframe_id=timeframe.id,
        open_time=start,
        close_time=start + timedelta(minutes=15),
        open=1,
        high=2,
        low=0.5,
        close=1.5,
        volume=10,
    )
    window = WindowModel(
        symbol_id=symbol.id,
        timeframe_id=timeframe.id,
        window_size=64,
        future_horizon=20,
        window_start=start,
        window_end=start + timedelta(minutes=15),
        future_end=start + timedelta(minutes=30),
        features={},
        outcomes={},
        regime={},
    )
    session_row = ResearchSessionModel(name="test", parameters={})
    sync_session.add_all([candle, window, session_row])
    sync_session.flush()
    embedding = EmbeddingModel(
        window_id=window.id,
        model_name="temporal_cnn",
        dimension=128,
        qdrant_collection="pattern_find_temporal_cnn_128_cosine",
        qdrant_point_id="00000000-0000-0000-0000-000000000000",
        embedding_metadata={},
    )
    search = SimilaritySearchResultModel(
        session_id=session_row.id,
        query_window_id=window.id,
        parameters={},
        results=[],
    )
    sync_session.add_all([embedding, search])
    sync_session.flush()
    sync_session.add_all(
        [
            AnalysisResultModel(search_result_id=search.id, statistics={}, histograms={}),
            ExportedImageModel(
                search_result_id=search.id,
                window_id=window.id,
                image_type="current_window",
                path="exports/BTCUSDT/15m/test.png",
                image_metadata={},
            ),
        ]
    )
    sync_session.flush()

    summary = await service.cleanup(session, "candles", delete_files=False, delete_qdrant=False)

    assert summary["deleted"] == {
        "images": 1,
        "analyses": 1,
        "searches": 1,
        "embeddings": 1,
        "windows": 1,
        "candles": 1,
    }
    assert sync_session.query(SymbolModel).count() == 1
    assert sync_session.query(CandleModel).count() == 0
    assert sync_session.query(WindowModel).count() == 0
