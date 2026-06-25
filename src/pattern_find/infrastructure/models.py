from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import BigInteger, Boolean, DateTime, Float, ForeignKey, Index, Integer, JSON, String, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


JsonType = JSON().with_variant(JSONB, "postgresql")
BigIdType = BigInteger().with_variant(Integer, "sqlite")


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SymbolModel(Base, TimestampMixin):
    __tablename__ = "symbols"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    exchange: Mapped[str] = mapped_column(String(64), default="binance_futures")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class TimeframeModel(Base, TimestampMixin):
    __tablename__ = "timeframes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(16), unique=True, index=True)
    seconds: Mapped[int] = mapped_column(Integer)


class CandleModel(Base, TimestampMixin):
    __tablename__ = "candles"
    __table_args__ = (
        UniqueConstraint("symbol_id", "timeframe_id", "open_time", name="uq_candle_identity"),
        Index("ix_candles_symbol_timeframe_open", "symbol_id", "timeframe_id", "open_time"),
    )

    id: Mapped[int] = mapped_column(BigIdType, primary_key=True)
    symbol_id: Mapped[int] = mapped_column(ForeignKey("symbols.id"))
    timeframe_id: Mapped[int] = mapped_column(ForeignKey("timeframes.id"))
    open_time: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    close_time: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    open: Mapped[float] = mapped_column(Float)
    high: Mapped[float] = mapped_column(Float)
    low: Mapped[float] = mapped_column(Float)
    close: Mapped[float] = mapped_column(Float)
    volume: Mapped[float] = mapped_column(Float)
    quote_volume: Mapped[float] = mapped_column(Float, default=0)
    trade_count: Mapped[int] = mapped_column(Integer, default=0)
    taker_buy_base_volume: Mapped[float] = mapped_column(Float, default=0)
    taker_buy_quote_volume: Mapped[float] = mapped_column(Float, default=0)


class WindowModel(Base, TimestampMixin):
    __tablename__ = "windows"
    __table_args__ = (
        UniqueConstraint(
            "symbol_id",
            "timeframe_id",
            "window_size",
            "future_horizon",
            "window_start",
            name="uq_window_identity",
        ),
        Index("ix_windows_lookup", "symbol_id", "timeframe_id", "window_size", "future_horizon", "window_end"),
    )

    id: Mapped[int] = mapped_column(BigIdType, primary_key=True)
    symbol_id: Mapped[int] = mapped_column(ForeignKey("symbols.id"))
    timeframe_id: Mapped[int] = mapped_column(ForeignKey("timeframes.id"))
    window_size: Mapped[int] = mapped_column(Integer)
    future_horizon: Mapped[int] = mapped_column(Integer)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    future_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    features: Mapped[dict[str, Any]] = mapped_column(JsonType)
    outcomes: Mapped[dict[str, Any]] = mapped_column(JsonType)
    regime: Mapped[dict[str, Any]] = mapped_column(JsonType)


class EmbeddingModel(Base, TimestampMixin):
    __tablename__ = "embeddings"
    __table_args__ = (UniqueConstraint("window_id", "model_name", "dimension", name="uq_embedding_identity"),)

    id: Mapped[int] = mapped_column(BigIdType, primary_key=True)
    window_id: Mapped[int] = mapped_column(ForeignKey("windows.id"))
    model_name: Mapped[str] = mapped_column(String(64))
    dimension: Mapped[int] = mapped_column(Integer)
    qdrant_collection: Mapped[str] = mapped_column(String(128))
    qdrant_point_id: Mapped[str] = mapped_column(String(64), unique=True)
    embedding_metadata: Mapped[dict[str, Any]] = mapped_column("metadata", JsonType)


class ResearchSessionModel(Base, TimestampMixin):
    __tablename__ = "research_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(32), default="created")
    parameters: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    searches: Mapped[list["SimilaritySearchResultModel"]] = relationship(back_populates="session")


class SimilaritySearchResultModel(Base, TimestampMixin):
    __tablename__ = "similarity_search_results"

    id: Mapped[int] = mapped_column(BigIdType, primary_key=True)
    session_id: Mapped[int | None] = mapped_column(ForeignKey("research_sessions.id"), nullable=True)
    query_window_id: Mapped[int | None] = mapped_column(ForeignKey("windows.id"), nullable=True)
    parameters: Mapped[dict[str, Any]] = mapped_column(JsonType)
    results: Mapped[list[dict[str, Any]]] = mapped_column(JsonType)
    session: Mapped[ResearchSessionModel | None] = relationship(back_populates="searches")


class AnalysisResultModel(Base, TimestampMixin):
    __tablename__ = "analysis_results"

    id: Mapped[int] = mapped_column(BigIdType, primary_key=True)
    search_result_id: Mapped[int | None] = mapped_column(ForeignKey("similarity_search_results.id"), nullable=True)
    statistics: Mapped[dict[str, Any]] = mapped_column(JsonType)
    histograms: Mapped[dict[str, Any]] = mapped_column(JsonType)


class ExportedImageModel(Base, TimestampMixin):
    __tablename__ = "exported_images"

    id: Mapped[int] = mapped_column(BigIdType, primary_key=True)
    search_result_id: Mapped[int | None] = mapped_column(ForeignKey("similarity_search_results.id"), nullable=True)
    window_id: Mapped[int | None] = mapped_column(ForeignKey("windows.id"), nullable=True)
    image_type: Mapped[str] = mapped_column(String(64))
    path: Mapped[str] = mapped_column(String(512))
    image_metadata: Mapped[dict[str, Any]] = mapped_column("metadata", JsonType)
