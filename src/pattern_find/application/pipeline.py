from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession

from pattern_find.application.embeddings import EncoderFactory, stable_point_id
from pattern_find.application.export import ImageExportService
from pattern_find.application.features import FeatureEngineeringService
from pattern_find.application.windows import SlidingWindowGenerator
from pattern_find.domain.exceptions import NotFoundError, ValidationError
from pattern_find.infrastructure.repositories import (
    CandleRepository,
    EmbeddingRepository,
    ReferenceRepository,
    ResearchRepository,
    WindowRepository,
)
from pattern_find.infrastructure.vector_store import QdrantVectorStore


def candles_to_frame(candles: list[Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "open_time": candle.open_time,
                "close_time": candle.close_time,
                "open": candle.open,
                "high": candle.high,
                "low": candle.low,
                "close": candle.close,
                "volume": candle.volume,
            }
            for candle in candles
        ]
    )


class WindowPipeline:
    def __init__(self, feature_service: FeatureEngineeringService):
        self.generator = SlidingWindowGenerator(feature_service)

    async def generate(
        self,
        session: AsyncSession,
        symbol_name: str,
        timeframe_name: str,
        window_size: int,
        future_horizon: int,
    ) -> dict[str, Any]:
        refs = ReferenceRepository(session)
        symbol = await refs.get_or_create_symbol(symbol_name.upper())
        timeframe = await refs.get_or_create_timeframe(timeframe_name)
        candles = await CandleRepository(session).list_for_range(symbol.id, timeframe.id)
        windows = self.generator.generate(candles_to_frame(candles), window_size, future_horizon)
        if not windows:
            raise ValidationError(
                "Not enough candles to generate windows. Download more history or use a smaller window/horizon."
            )
        count = await WindowRepository(session).upsert_many(symbol.id, timeframe.id, windows)
        return {"symbol": symbol.name, "timeframe": timeframe.name, "windows": count}


class EmbeddingPipeline:
    def __init__(
        self,
        feature_service: FeatureEngineeringService,
        encoder_factory: EncoderFactory,
        vector_store: QdrantVectorStore,
        default_metric: str,
    ):
        self.feature_service = feature_service
        self.encoder_factory = encoder_factory
        self.vector_store = vector_store
        self.default_metric = default_metric

    async def embed(
        self,
        session: AsyncSession,
        model_name: str | None,
        metric: str | None,
        batch_size: int,
        symbol_name: str | None = None,
        timeframe_name: str | None = None,
    ) -> dict[str, Any]:
        await self.vector_store.require_available()
        refs = ReferenceRepository(session)
        symbol_id = (await refs.get_or_create_symbol(symbol_name.upper())).id if symbol_name else None
        timeframe_id = (await refs.get_or_create_timeframe(timeframe_name)).id if timeframe_name else None
        encoder = self.encoder_factory.create(model_name)
        selected_metric = metric or self.default_metric
        collection = self.vector_store.collection_name(encoder.name, encoder.dimension, selected_metric)
        await self.vector_store.ensure_collection(collection, encoder.dimension, selected_metric)
        windows = await WindowRepository(session).list_unembedded(
            encoder.name,
            encoder.dimension,
            batch_size,
            symbol_id=symbol_id,
            timeframe_id=timeframe_id,
        )
        tensors = [np.array(window.features["feature_matrix"], dtype=np.float32) for window in windows]
        vectors = encoder.encode_batch(tensors)
        point_ids = [stable_point_id(window.id, encoder.name, encoder.dimension) for window in windows]
        payloads = [self._payload(window) for window in windows]
        await self.vector_store.upsert(collection, vectors, point_ids, payloads)
        rows = [
            {
                "window_id": window.id,
                "model_name": encoder.name,
                "dimension": encoder.dimension,
                "qdrant_collection": collection,
                "qdrant_point_id": point_id,
                "metadata": payload,
            }
            for window, point_id, payload in zip(windows, point_ids, payloads, strict=True)
        ]
        await EmbeddingRepository(session).upsert_many(rows)
        return {"embedded": len(rows), "collection": collection, "model": encoder.name, "dimension": encoder.dimension}

    @staticmethod
    def _payload(window: Any) -> dict[str, Any]:
        features = window.features
        outcomes = window.outcomes
        return {
            "window_id": window.id,
            "symbol_id": window.symbol_id,
            "timeframe_id": window.timeframe_id,
            "window_start": window.window_start.isoformat(),
            "window_end": window.window_end.isoformat(),
            "future_end": window.future_end.isoformat(),
            "window_size": window.window_size,
            "future_horizon": window.future_horizon,
            "volatility": features.get("volatility"),
            "atr": features.get("atr"),
            "rsi": features.get("rsi"),
            "macd": features.get("macd"),
            "ema_slope": features.get("ema_slope"),
            "vwap_distance": features.get("vwap_distance"),
            "trend_regime": window.regime.get("trend"),
            "volume_profile": features.get("volume_profile"),
            "regime": window.regime,
            "future_return": outcomes.get("future_return"),
            "future_returns": outcomes.get("future_returns"),
            "mfe": outcomes.get("mfe"),
            "mae": outcomes.get("mae"),
            "maximum_rally": outcomes.get("maximum_rally"),
            "maximum_drawdown": outcomes.get("maximum_drawdown"),
        }


class SearchPipeline:
    def __init__(
        self,
        feature_service: FeatureEngineeringService,
        encoder_factory: EncoderFactory,
        vector_store: QdrantVectorStore,
        export_service: ImageExportService,
        default_metric: str,
        auto_export_limit: int = 10,
    ):
        self.feature_service = feature_service
        self.encoder_factory = encoder_factory
        self.vector_store = vector_store
        self.export_service = export_service
        self.default_metric = default_metric
        self.auto_export_limit = auto_export_limit

    async def search(
        self,
        session: AsyncSession,
        symbol_name: str,
        timeframe_name: str,
        window_size: int,
        future_horizon: int,
        top_k: int,
        model_name: str | None,
        metric: str | None,
        regime_filter: dict[str, str] | None,
        min_similarity: float | None,
    ) -> dict[str, Any]:
        await self.vector_store.require_available()
        refs = ReferenceRepository(session)
        symbol = await refs.get_or_create_symbol(symbol_name.upper())
        timeframe = await refs.get_or_create_timeframe(timeframe_name)
        query_window = await WindowRepository(session).latest(symbol.id, timeframe.id, window_size, future_horizon)
        encoder = self.encoder_factory.create(model_name)
        tensor = np.array(query_window.features["feature_matrix"], dtype=np.float32)
        vector = encoder.encode_batch([tensor])[0]
        selected_metric = metric or self.default_metric
        collection = self.vector_store.collection_name(encoder.name, encoder.dimension, selected_metric)
        matches = await self.vector_store.search(collection, vector, top_k, selected_metric, regime_filter, min_similarity)
        results = [
            {"point_id": match.point_id, "window_id": match.window_id, "score": match.score, "payload": match.payload}
            for match in matches
            if match.window_id != query_window.id
        ]
        search = await ResearchRepository(session).save_search(
            parameters={
                "symbol": symbol.name,
                "timeframe": timeframe.name,
                "window_size": window_size,
                "future_horizon": future_horizon,
                "top_k": top_k,
                "model": encoder.name,
                "metric": selected_metric,
                "regime_filter": regime_filter,
                "min_similarity": min_similarity,
            },
            results=results,
            query_window_id=query_window.id,
        )
        images = await self._export_matches(
            session,
            symbol.id,
            timeframe.id,
            symbol.name,
            timeframe.name,
            query_window.id,
            search.id,
            results[: self.auto_export_limit],
        )
        return {"search_id": search.id, "query_window_id": query_window.id, "results": results, "images": images}

    async def _export_matches(
        self,
        session: AsyncSession,
        symbol_id: int,
        timeframe_id: int,
        symbol_name: str,
        timeframe_name: str,
        query_window_id: int,
        search_id: int,
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not results:
            return []
        window_repo = WindowRepository(session)
        candle_repo = CandleRepository(session)
        research_repo = ResearchRepository(session)
        query_window = await window_repo.get(query_window_id)
        query_candles = await candle_repo.list_for_range(
            symbol_id,
            timeframe_id,
            query_window.window_start,
            query_window.window_end,
        )
        current_frame = self._frame_with_indicators(candles_to_frame(query_candles))
        if current_frame.empty:
            return []
        saved_images: list[dict[str, Any]] = []
        for index, result in enumerate(results, start=1):
            window_id = result.get("window_id")
            if not window_id:
                continue
            historical = await window_repo.get(int(window_id))
            context_candles = await candle_repo.list_for_range(
                symbol_id,
                timeframe_id,
                historical.window_start,
                historical.future_end,
            )
            context_frame = self._frame_with_indicators(candles_to_frame(context_candles))
            if context_frame.empty:
                continue
            historical_frame = context_frame[context_frame["open_time"] <= historical.window_end]
            future_frame = context_frame[context_frame["open_time"] > historical.window_end]
            if historical_frame.empty or future_frame.empty:
                continue
            metadata = {
                "pattern_number": index,
                "search_id": search_id,
                "similarity_score": result.get("score"),
                "future_return": result.get("payload", {}).get("future_return"),
                "historical_date": historical.window_start.isoformat(),
                "current_date": query_window.window_start.isoformat(),
                "window_id": historical.id,
            }
            exports = self.export_service.export_occurrence(
                symbol_name,
                timeframe_name,
                current_frame,
                historical_frame,
                future_frame,
                metadata,
            )
            for item in exports:
                image = await research_repo.save_image(
                    item["image_type"],
                    item["path"],
                    item["metadata"],
                    historical.id,
                    search_id,
                )
                saved_images.append({"id": image.id, "type": image.image_type, "path": image.path})
        return saved_images

    def _frame_with_indicators(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame
        return self.feature_service.compute(frame).frame
