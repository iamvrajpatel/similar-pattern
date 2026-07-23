from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from pattern_find.application.analysis import ProbabilisticAnalysisService
from pattern_find.application.downloader import HistoricalDownloader
from pattern_find.application.embeddings import EncoderFactory
from pattern_find.application.export import ImageExportService
from pattern_find.application.features import FeatureEngineeringService
from pattern_find.application.pipeline import EmbeddingPipeline, ForecastPipeline, SearchPipeline, WindowPipeline
from pattern_find.infrastructure.binance import BinanceFuturesClient
from pattern_find.infrastructure.config import Settings
from pattern_find.infrastructure.vector_store import QdrantVectorStore


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def get_binance_client(request: Request) -> BinanceFuturesClient:
    return request.app.state.binance_client


def get_downloader(request: Request) -> HistoricalDownloader:
    return HistoricalDownloader(request.app.state.binance_client)


def get_feature_service() -> FeatureEngineeringService:
    return FeatureEngineeringService()


def get_vector_store(request: Request) -> QdrantVectorStore:
    return request.app.state.vector_store


def get_window_pipeline(request: Request) -> WindowPipeline:
    settings: Settings = request.app.state.settings
    return WindowPipeline(FeatureEngineeringService(), settings.research.window_candle_chunk_size)


def get_embedding_pipeline(request: Request) -> EmbeddingPipeline:
    settings: Settings = request.app.state.settings
    return EmbeddingPipeline(
        feature_service=FeatureEngineeringService(),
        encoder_factory=EncoderFactory(settings.embedding, settings.runtime),
        vector_store=request.app.state.vector_store,
        default_metric=settings.similarity.metric,
    )


def get_search_pipeline(request: Request) -> SearchPipeline:
    settings: Settings = request.app.state.settings
    return SearchPipeline(
        feature_service=FeatureEngineeringService(),
        encoder_factory=EncoderFactory(settings.embedding, settings.runtime),
        vector_store=request.app.state.vector_store,
        export_service=ImageExportService(settings.exports),
        default_metric=settings.similarity.metric,
    )


def get_forecast_pipeline(request: Request) -> ForecastPipeline:
    settings: Settings = request.app.state.settings
    return ForecastPipeline(
        feature_service=FeatureEngineeringService(),
        encoder_factory=EncoderFactory(settings.embedding, settings.runtime),
        vector_store=request.app.state.vector_store,
        export_service=ImageExportService(settings.exports),
        analysis_service=ProbabilisticAnalysisService(),
        default_metric=settings.similarity.metric,
    )


def get_analysis_service() -> ProbabilisticAnalysisService:
    return ProbabilisticAnalysisService()


def get_export_service(request: Request) -> ImageExportService:
    return ImageExportService(request.app.state.settings.exports)
