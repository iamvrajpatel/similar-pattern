from __future__ import annotations

from datetime import datetime
from collections.abc import AsyncIterator, Iterator
from typing import Any

from sqlalchemy import Select, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from pattern_find.domain.exceptions import NotFoundError, ValidationError
from pattern_find.infrastructure.config import SUPPORTED_TIMEFRAMES
from pattern_find.infrastructure.models import (
    AnalysisResultModel,
    CandleModel,
    EmbeddingModel,
    ExportedImageModel,
    ResearchSessionModel,
    SimilaritySearchResultModel,
    SymbolModel,
    TimeframeModel,
    WindowModel,
)


def dialect_insert(session: AsyncSession, model: Any) -> Any:
    dialect_name = session.get_bind().dialect.name
    if dialect_name == "sqlite":
        return sqlite_insert(model)
    return pg_insert(model)


def conflict_update_statement(
    session: AsyncSession,
    statement: Any,
    constraint: str,
    index_elements: list[str],
    set_: dict[str, Any],
) -> Any:
    dialect_name = session.get_bind().dialect.name
    if dialect_name == "sqlite":
        return statement.on_conflict_do_update(index_elements=index_elements, set_=set_)
    return statement.on_conflict_do_update(constraint=constraint, set_=set_)


def chunk_size_for_upsert(session: AsyncSession, column_count: int) -> int:
    dialect_name = session.get_bind().dialect.name
    parameter_budget = 900 if dialect_name == "sqlite" else 30000
    return max(1, parameter_budget // max(1, column_count))


def chunked_rows(rows: list[dict[str, Any]], chunk_size: int) -> Iterator[list[dict[str, Any]]]:
    for index in range(0, len(rows), chunk_size):
        yield rows[index : index + chunk_size]


class ReferenceRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def seed_defaults(self, symbols: list[str], timeframes: list[str]) -> None:
        for symbol in symbols:
            await self.get_or_create_symbol(symbol)
        for timeframe in timeframes:
            await self.get_or_create_timeframe(timeframe)

    async def get_or_create_symbol(self, name: str) -> SymbolModel:
        result = await self.session.scalar(select(SymbolModel).where(SymbolModel.name == name))
        if result:
            return result
        model = SymbolModel(name=name)
        self.session.add(model)
        await self.session.flush()
        return model

    async def get_or_create_timeframe(self, name: str) -> TimeframeModel:
        if name not in SUPPORTED_TIMEFRAMES:
            raise ValidationError(f"Unsupported timeframe: {name}")
        result = await self.session.scalar(select(TimeframeModel).where(TimeframeModel.name == name))
        if result:
            return result
        model = TimeframeModel(name=name, seconds=SUPPORTED_TIMEFRAMES[name])
        self.session.add(model)
        await self.session.flush()
        return model

    async def list_symbols(self) -> list[SymbolModel]:
        result = await self.session.scalars(select(SymbolModel).order_by(SymbolModel.name))
        return list(result)

    async def list_timeframes(self) -> list[TimeframeModel]:
        result = await self.session.scalars(select(TimeframeModel).order_by(TimeframeModel.seconds))
        return list(result)


class CandleRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def upsert_many(self, symbol_id: int, timeframe_id: int, candles: list[dict[str, Any]]) -> int:
        if not candles:
            return 0
        rows = [dict(row, symbol_id=symbol_id, timeframe_id=timeframe_id) for row in candles]
        for batch in chunked_rows(rows, chunk_size_for_upsert(self.session, len(rows[0]))):
            statement = dialect_insert(self.session, CandleModel).values(batch)
            update_columns = {
                "close_time": statement.excluded.close_time,
                "open": statement.excluded.open,
                "high": statement.excluded.high,
                "low": statement.excluded.low,
                "close": statement.excluded.close,
                "volume": statement.excluded.volume,
                "quote_volume": statement.excluded.quote_volume,
                "trade_count": statement.excluded.trade_count,
                "taker_buy_base_volume": statement.excluded.taker_buy_base_volume,
                "taker_buy_quote_volume": statement.excluded.taker_buy_quote_volume,
            }
            await self.session.execute(
                conflict_update_statement(
                    self.session,
                    statement,
                    "uq_candle_identity",
                    ["symbol_id", "timeframe_id", "open_time"],
                    set_=update_columns,
                )
            )
        return len(rows)

    async def range_bounds(self, symbol_id: int, timeframe_id: int) -> tuple[datetime | None, datetime | None]:
        row = await self.session.execute(
            select(func.min(CandleModel.open_time), func.max(CandleModel.open_time)).where(
                CandleModel.symbol_id == symbol_id,
                CandleModel.timeframe_id == timeframe_id,
            )
        )
        return row.one()

    async def list_for_range(
        self,
        symbol_id: int,
        timeframe_id: int,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> list[CandleModel]:
        statement: Select[tuple[CandleModel]] = select(CandleModel).where(
            CandleModel.symbol_id == symbol_id,
            CandleModel.timeframe_id == timeframe_id,
        )
        if start:
            statement = statement.where(CandleModel.open_time >= start)
        if end:
            statement = statement.where(CandleModel.open_time <= end)
        statement = statement.order_by(CandleModel.open_time)
        if limit:
            statement = statement.limit(limit)
        result = await self.session.scalars(statement)
        return list(result)

    async def iter_for_range_chunks(
        self,
        symbol_id: int,
        timeframe_id: int,
        chunk_size: int,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> AsyncIterator[list[CandleModel]]:
        cursor = start
        resumed = False
        while True:
            statement: Select[tuple[CandleModel]] = select(CandleModel).where(
                CandleModel.symbol_id == symbol_id,
                CandleModel.timeframe_id == timeframe_id,
            )
            if cursor:
                comparator = CandleModel.open_time > cursor if resumed else CandleModel.open_time >= cursor
                statement = statement.where(comparator)
            if end:
                statement = statement.where(CandleModel.open_time <= end)
            statement = statement.order_by(CandleModel.open_time).limit(chunk_size)
            result = await self.session.scalars(statement)
            chunk = list(result)
            if not chunk:
                break
            yield chunk
            cursor = chunk[-1].open_time
            resumed = True
            if len(chunk) < chunk_size:
                break

    async def list_latest(self, symbol_id: int, timeframe_id: int, limit: int) -> list[CandleModel]:
        result = await self.session.scalars(
            select(CandleModel)
            .where(
                CandleModel.symbol_id == symbol_id,
                CandleModel.timeframe_id == timeframe_id,
            )
            .order_by(CandleModel.open_time.desc())
            .limit(limit)
        )
        return list(reversed(list(result)))

    async def detect_gaps(self, symbol_id: int, timeframe_id: int, timeframe_seconds: int) -> list[dict[str, datetime]]:
        candles = await self.list_for_range(symbol_id, timeframe_id)
        gaps: list[dict[str, datetime]] = []
        expected_delta = timeframe_seconds
        for previous, current in zip(candles, candles[1:]):
            delta = int((current.open_time - previous.open_time).total_seconds())
            if delta > expected_delta:
                gaps.append({"start": previous.open_time, "end": current.open_time})
        return gaps


class WindowRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def upsert_many(
        self,
        symbol_id: int,
        timeframe_id: int,
        windows: list[dict[str, Any]],
    ) -> int:
        if not windows:
            return 0
        rows = [dict(row, symbol_id=symbol_id, timeframe_id=timeframe_id) for row in windows]
        for batch in chunked_rows(rows, chunk_size_for_upsert(self.session, len(rows[0]))):
            statement = dialect_insert(self.session, WindowModel).values(batch)
            await self.session.execute(
                conflict_update_statement(
                    self.session,
                    statement,
                    "uq_window_identity",
                    ["symbol_id", "timeframe_id", "window_size", "future_horizon", "window_start"],
                    set_={
                        "future_end": statement.excluded.future_end,
                        "features": statement.excluded.features,
                        "outcomes": statement.excluded.outcomes,
                        "regime": statement.excluded.regime,
                    },
                )
            )
        return len(rows)

    async def list_unembedded(
        self,
        model_name: str,
        dimension: int,
        limit: int,
        symbol_id: int | None = None,
        timeframe_id: int | None = None,
    ) -> list[WindowModel]:
        statement = (
            select(WindowModel)
            .outerjoin(
                EmbeddingModel,
                (EmbeddingModel.window_id == WindowModel.id)
                & (EmbeddingModel.model_name == model_name)
                & (EmbeddingModel.dimension == dimension),
            )
            .where(EmbeddingModel.id.is_(None))
            .order_by(WindowModel.window_end)
            .limit(limit)
        )
        if symbol_id:
            statement = statement.where(WindowModel.symbol_id == symbol_id)
        if timeframe_id:
            statement = statement.where(WindowModel.timeframe_id == timeframe_id)
        result = await self.session.scalars(statement)
        return list(result)

    async def latest(self, symbol_id: int, timeframe_id: int, window_size: int, future_horizon: int) -> WindowModel:
        model = await self.session.scalar(
            select(WindowModel)
            .where(
                WindowModel.symbol_id == symbol_id,
                WindowModel.timeframe_id == timeframe_id,
                WindowModel.window_size == window_size,
                WindowModel.future_horizon == future_horizon,
            )
            .order_by(WindowModel.window_end.desc())
            .limit(1)
        )
        if not model:
            raise NotFoundError("No generated windows match the query parameters")
        return model

    async def get(self, window_id: int) -> WindowModel:
        model = await self.session.get(WindowModel, window_id)
        if not model:
            raise NotFoundError(f"Window not found: {window_id}")
        return model


class EmbeddingRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def upsert_many(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        storage_rows = [
            {
                "window_id": row["window_id"],
                "model_name": row["model_name"],
                "dimension": row["dimension"],
                "qdrant_collection": row["qdrant_collection"],
                "qdrant_point_id": row["qdrant_point_id"],
                "metadata": row["metadata"],
            }
            for row in rows
        ]
        for batch in chunked_rows(storage_rows, chunk_size_for_upsert(self.session, len(storage_rows[0]))):
            statement = dialect_insert(self.session, EmbeddingModel.__table__).values(batch)
            await self.session.execute(
                conflict_update_statement(
                    self.session,
                    statement,
                    "uq_embedding_identity",
                    ["window_id", "model_name", "dimension"],
                    set_={
                        "qdrant_collection": statement.excluded.qdrant_collection,
                        "qdrant_point_id": statement.excluded.qdrant_point_id,
                        "metadata": statement.excluded["metadata"],
                    },
                )
            )
        return len(rows)


class ResearchRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_session(self, name: str, parameters: dict[str, Any]) -> ResearchSessionModel:
        model = ResearchSessionModel(name=name, parameters=parameters)
        self.session.add(model)
        await self.session.flush()
        return model

    async def save_search(
        self,
        parameters: dict[str, Any],
        results: list[dict[str, Any]],
        query_window_id: int | None = None,
        session_id: int | None = None,
    ) -> SimilaritySearchResultModel:
        model = SimilaritySearchResultModel(
            parameters=parameters,
            results=results,
            query_window_id=query_window_id,
            session_id=session_id,
        )
        self.session.add(model)
        await self.session.flush()
        return model

    async def latest_search(self) -> SimilaritySearchResultModel | None:
        return await self.session.scalar(
            select(SimilaritySearchResultModel)
            .order_by(SimilaritySearchResultModel.created_at.desc(), SimilaritySearchResultModel.id.desc())
            .limit(1)
        )

    async def save_analysis(
        self,
        statistics: dict[str, Any],
        histograms: dict[str, Any],
        search_result_id: int | None = None,
    ) -> AnalysisResultModel:
        model = AnalysisResultModel(
            search_result_id=search_result_id,
            statistics=statistics,
            histograms=histograms,
        )
        self.session.add(model)
        await self.session.flush()
        return model

    async def save_image(
        self,
        image_type: str,
        path: str,
        metadata: dict[str, Any],
        window_id: int | None = None,
        search_result_id: int | None = None,
    ) -> ExportedImageModel:
        model = ExportedImageModel(
            image_type=image_type,
            path=path,
            image_metadata=metadata,
            window_id=window_id,
            search_result_id=search_result_id,
        )
        self.session.add(model)
        await self.session.flush()
        return model

    async def list_gallery(self, limit: int = 100) -> list[ExportedImageModel]:
        result = await self.session.scalars(
            select(ExportedImageModel).order_by(ExportedImageModel.created_at.desc()).limit(limit)
        )
        return list(result)

    async def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for name, model in {
            "symbols": SymbolModel,
            "timeframes": TimeframeModel,
            "candles": CandleModel,
            "windows": WindowModel,
            "embeddings": EmbeddingModel,
            "searches": SimilaritySearchResultModel,
            "analyses": AnalysisResultModel,
            "images": ExportedImageModel,
            "sessions": ResearchSessionModel,
        }.items():
            counts[name] = int(await self.session.scalar(select(func.count()).select_from(model)) or 0)
        return counts
