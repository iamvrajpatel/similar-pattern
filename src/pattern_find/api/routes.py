from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from pattern_find.api.dependencies import (
    get_analysis_service,
    get_downloader,
    get_embedding_pipeline,
    get_export_service,
    get_forecast_pipeline,
    get_search_pipeline,
    get_session,
    get_settings,
    get_vector_store,
    get_window_pipeline,
)
from pattern_find.api.schemas import (
    AnalyzeRequest,
    CleanupRequest,
    DownloadRequest,
    EmbedRequest,
    ExportRequest,
    ForecastRequest,
    GenerateWindowsRequest,
    SearchRequest,
)
from pattern_find.application.analysis import ProbabilisticAnalysisService
from pattern_find.application.cleanup import CleanupService
from pattern_find.application.downloader import HistoricalDownloader
from pattern_find.application.embeddings import EncoderFactory
from pattern_find.application.export import ImageExportService
from pattern_find.application.pipeline import EmbeddingPipeline, ForecastPipeline, SearchPipeline, WindowPipeline, candles_to_frame
from pattern_find.domain.exceptions import NotFoundError, ValidationError
from pattern_find.infrastructure.config import SUPPORTED_TIMEFRAMES, Settings
from pattern_find.infrastructure.models import SimilaritySearchResultModel
from pattern_find.infrastructure.repositories import CandleRepository, ReferenceRepository, ResearchRepository, WindowRepository
from pattern_find.infrastructure.vector_store import QdrantVectorStore

router = APIRouter(prefix="/api")

GALLERY_IMAGE_ORDER = {
    "current_window": 0,
    "historical_matching_window": 1,
    "overlay_comparison": 2,
    "future_movement": 3,
    "full_context": 4,
}


@router.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "probabilistic": True}


@router.post("/download")
async def download(
    request: DownloadRequest,
    session: AsyncSession = Depends(get_session),
    downloader: HistoricalDownloader = Depends(get_downloader),
) -> dict[str, Any]:
    start = request.start or datetime.now(tz=UTC) - timedelta(days=30)
    if request.incremental:
        return await downloader.incremental(session, request.symbol, request.timeframe)
    return await downloader.download(session, request.symbol, request.timeframe, start, request.end)


@router.post("/history")
async def generate_history(
    request: GenerateWindowsRequest,
    session: AsyncSession = Depends(get_session),
    pipeline: WindowPipeline = Depends(get_window_pipeline),
) -> dict[str, Any]:
    return await pipeline.generate(
        session,
        request.symbol,
        request.timeframe,
        request.window_size,
        request.future_horizon,
    )


@router.post("/embed")
async def embed(
    request: EmbedRequest,
    session: AsyncSession = Depends(get_session),
    pipeline: EmbeddingPipeline = Depends(get_embedding_pipeline),
) -> dict[str, Any]:
    return await pipeline.embed(
        session,
        request.model,
        request.metric,
        request.batch_size,
        symbol_name=request.symbol,
        timeframe_name=request.timeframe,
    )


@router.post("/search")
async def search(
    request: SearchRequest,
    session: AsyncSession = Depends(get_session),
    pipeline: SearchPipeline = Depends(get_search_pipeline),
) -> dict[str, Any]:
    return await pipeline.search(
        session,
        request.symbol,
        request.timeframe,
        request.window_size,
        request.future_horizon,
        request.top_k,
        request.embedding_model,
        request.distance_metric,
        request.regime_filter,
        request.min_similarity,
    )


@router.post("/forecast")
async def forecast(
    request: ForecastRequest,
    session: AsyncSession = Depends(get_session),
    pipeline: ForecastPipeline = Depends(get_forecast_pipeline),
) -> dict[str, Any]:
    return await pipeline.forecast(
        session,
        request.symbol,
        request.timeframe,
        request.window_size,
        request.future_horizon,
        request.top_k,
        request.embedding_model,
        request.distance_metric,
        request.regime_filter,
        request.min_similarity,
    )


@router.post("/analyze")
async def analyze(
    request: AnalyzeRequest,
    session: AsyncSession = Depends(get_session),
    service: ProbabilisticAnalysisService = Depends(get_analysis_service),
) -> dict[str, Any]:
    result = service.analyze(request.matches, request.monte_carlo)
    saved = await ResearchRepository(session).save_analysis(
        result["statistics"],
        result["histograms"],
        search_result_id=request.search_result_id,
    )
    return {"analysis_id": saved.id, **result}


@router.post("/export")
async def export_images(
    request: ExportRequest,
    session: AsyncSession = Depends(get_session),
    service: ImageExportService = Depends(get_export_service),
) -> dict[str, Any]:
    windows = WindowRepository(session)
    current = await windows.get(request.current_window_id)
    historical = await windows.get(request.historical_window_id)
    refs = ReferenceRepository(session)
    symbol = await refs.get_or_create_symbol(request.symbol.upper())
    timeframe = await refs.get_or_create_timeframe(request.timeframe)
    candles = CandleRepository(session)
    current_candles = await candles.list_for_range(symbol.id, timeframe.id, current.window_start, current.window_end)
    historical_context = await candles.list_for_range(symbol.id, timeframe.id, historical.window_start, historical.future_end)
    historical_frame = candles_to_frame(historical_context)
    window_frame = candles_to_frame(current_candles)
    if historical_frame.empty or window_frame.empty:
        raise ValidationError("Cannot export images because the selected windows do not have candle context.")
    historical_window = historical_frame[historical_frame["open_time"] <= historical.window_end]
    future_window = historical_frame[historical_frame["open_time"] > historical.window_end]
    if historical_window.empty or future_window.empty:
        raise ValidationError("Cannot export images because historical or future context is empty.")
    metadata = {
        "pattern_number": request.pattern_number,
        "similarity_score": request.similarity_score,
        "future_return": request.future_return,
        "historical_date": historical.window_start.isoformat(),
        "current_date": current.window_start.isoformat(),
    }
    exports = service.export_occurrence(request.symbol.upper(), request.timeframe, window_frame, historical_window, future_window, metadata)
    repo = ResearchRepository(session)
    saved = [
        await repo.save_image(item["image_type"], item["path"], item["metadata"], historical.id, request.search_result_id)
        for item in exports
    ]
    return {"images": [{"id": item.id, "type": item.image_type, "path": item.path} for item in saved]}


@router.get("/gallery")
async def gallery(session: AsyncSession = Depends(get_session), limit: int = 100) -> dict[str, Any]:
    images = await ResearchRepository(session).list_gallery(limit)
    flat_images = [
        {
            "id": image.id,
            "type": image.image_type,
            "path": image.path,
            "metadata": image.image_metadata,
            "created_at": image.created_at,
        }
        for image in images
    ]
    return {
        "images": flat_images,
        "groups": build_gallery_groups(flat_images),
    }


def build_gallery_groups(images: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for image in images:
        metadata = image.get("metadata") or {}
        search_id = metadata.get("search_id") or "unknown"
        pattern_number = metadata.get("pattern_number") or "unknown"
        window_id = metadata.get("window_id") or metadata.get("historical_window_id") or "unknown"
        group_id = f"search-{search_id}-pattern-{pattern_number}-window-{window_id}"
        group = groups.setdefault(
            group_id,
            {
                "group_id": group_id,
                "search_id": None if search_id == "unknown" else search_id,
                "pattern_number": None if pattern_number == "unknown" else pattern_number,
                "window_id": None if window_id == "unknown" else window_id,
                "historical_date": metadata.get("historical_date"),
                "current_date": metadata.get("current_date"),
                "similarity_score": metadata.get("similarity_score"),
                "future_return": metadata.get("future_return"),
                "regime": metadata.get("regime"),
                "images": [],
            },
        )
        group["images"].append(image)

    grouped = list(groups.values())
    for group in grouped:
        group["images"].sort(key=lambda item: GALLERY_IMAGE_ORDER.get(item.get("type"), 99))
    grouped.sort(
        key=lambda item: (
            str(item.get("search_id") or ""),
            int(item.get("pattern_number") or 0),
            str(item.get("historical_date") or ""),
        ),
        reverse=True,
    )
    return grouped


@router.get("/statistics")
async def statistics(session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
    return await ResearchRepository(session).counts()


@router.get("/settings")
async def settings(settings_obj: Settings = Depends(get_settings)) -> dict[str, Any]:
    return settings_obj.model_dump()


@router.post("/cleanup")
@router.post("/settings/cleanup")
async def cleanup_settings(
    request: CleanupRequest,
    session: AsyncSession = Depends(get_session),
    settings_obj: Settings = Depends(get_settings),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
) -> dict[str, Any]:
    service = CleanupService(settings_obj, vector_store)
    return await service.cleanup(
        session,
        request.target,
        delete_files=request.delete_files,
        delete_qdrant=request.delete_qdrant,
    )


@router.get("/models")
async def models(settings_obj: Settings = Depends(get_settings)) -> dict[str, Any]:
    return {"models": EncoderFactory(settings_obj.embedding, settings_obj.runtime).available_models()}


@router.get("/timeframes")
async def timeframes(session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
    rows = await ReferenceRepository(session).list_timeframes()
    if not rows:
        return {"timeframes": [{"name": name, "seconds": seconds} for name, seconds in SUPPORTED_TIMEFRAMES.items()]}
    return {"timeframes": [{"id": row.id, "name": row.name, "seconds": row.seconds} for row in rows]}


@router.get("/symbols")
async def symbols(session: AsyncSession = Depends(get_session), settings_obj: Settings = Depends(get_settings)) -> dict[str, Any]:
    rows = await ReferenceRepository(session).list_symbols()
    if not rows:
        return {"symbols": [{"name": symbol} for symbol in settings_obj.research.symbols]}
    return {"symbols": [{"id": row.id, "name": row.name, "exchange": row.exchange} for row in rows]}


@router.get("/history")
async def history(
    symbol: str,
    timeframe: str,
    limit: int = 500,
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    refs = ReferenceRepository(session)
    symbol_model = await refs.get_or_create_symbol(symbol.upper())
    timeframe_model = await refs.get_or_create_timeframe(timeframe)
    candles = await CandleRepository(session).list_for_range(symbol_model.id, timeframe_model.id, limit=limit)
    return {
        "candles": [
            {
                "time": candle.open_time.isoformat(),
                "open": candle.open,
                "high": candle.high,
                "low": candle.low,
                "close": candle.close,
                "volume": candle.volume,
            }
            for candle in candles
        ]
    }


@router.get("/search/latest")
async def latest_search(session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
    model = await ResearchRepository(session).latest_search()
    if not model:
        raise NotFoundError("No saved similarity search found")
    return {"id": model.id, "parameters": model.parameters, "results": model.results, "query_window_id": model.query_window_id}


@router.get("/search/{search_id}")
async def get_search(search_id: int, session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
    model = await session.scalar(select(SimilaritySearchResultModel).where(SimilaritySearchResultModel.id == search_id))
    if not model:
        raise NotFoundError(f"Search not found: {search_id}")
    return {"id": model.id, "parameters": model.parameters, "results": model.results, "query_window_id": model.query_window_id}
