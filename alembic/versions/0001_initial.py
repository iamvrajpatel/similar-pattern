"""initial schema

Revision ID: 0001_initial
Revises:
Create Date: 2026-06-25
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "symbols",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(length=32), nullable=False, unique=True, index=True),
        sa.Column("exchange", sa.String(length=64), nullable=False, server_default="binance_futures"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "timeframes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(length=16), nullable=False, unique=True, index=True),
        sa.Column("seconds", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "research_sessions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="created"),
        sa.Column("parameters", sa.JSON(), nullable=False, server_default=sa.text("'{}'::json")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "candles",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("symbol_id", sa.Integer(), sa.ForeignKey("symbols.id"), nullable=False),
        sa.Column("timeframe_id", sa.Integer(), sa.ForeignKey("timeframes.id"), nullable=False),
        sa.Column("open_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("close_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("open", sa.Float(), nullable=False),
        sa.Column("high", sa.Float(), nullable=False),
        sa.Column("low", sa.Float(), nullable=False),
        sa.Column("close", sa.Float(), nullable=False),
        sa.Column("volume", sa.Float(), nullable=False),
        sa.Column("quote_volume", sa.Float(), nullable=False, server_default="0"),
        sa.Column("trade_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("taker_buy_base_volume", sa.Float(), nullable=False, server_default="0"),
        sa.Column("taker_buy_quote_volume", sa.Float(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("symbol_id", "timeframe_id", "open_time", name="uq_candle_identity"),
    )
    op.create_index("ix_candles_symbol_timeframe_open", "candles", ["symbol_id", "timeframe_id", "open_time"])
    op.create_table(
        "windows",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("symbol_id", sa.Integer(), sa.ForeignKey("symbols.id"), nullable=False),
        sa.Column("timeframe_id", sa.Integer(), sa.ForeignKey("timeframes.id"), nullable=False),
        sa.Column("window_size", sa.Integer(), nullable=False),
        sa.Column("future_horizon", sa.Integer(), nullable=False),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("future_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("features", sa.JSON(), nullable=False),
        sa.Column("outcomes", sa.JSON(), nullable=False),
        sa.Column("regime", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("symbol_id", "timeframe_id", "window_size", "future_horizon", "window_start", name="uq_window_identity"),
    )
    op.create_index("ix_windows_lookup", "windows", ["symbol_id", "timeframe_id", "window_size", "future_horizon", "window_end"])
    op.create_table(
        "embeddings",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("window_id", sa.BigInteger(), sa.ForeignKey("windows.id"), nullable=False),
        sa.Column("model_name", sa.String(length=64), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("qdrant_collection", sa.String(length=128), nullable=False),
        sa.Column("qdrant_point_id", sa.String(length=64), nullable=False, unique=True),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("window_id", "model_name", "dimension", name="uq_embedding_identity"),
    )
    op.create_table(
        "similarity_search_results",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("session_id", sa.Integer(), sa.ForeignKey("research_sessions.id"), nullable=True),
        sa.Column("query_window_id", sa.BigInteger(), sa.ForeignKey("windows.id"), nullable=True),
        sa.Column("parameters", sa.JSON(), nullable=False),
        sa.Column("results", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "analysis_results",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("search_result_id", sa.BigInteger(), sa.ForeignKey("similarity_search_results.id"), nullable=True),
        sa.Column("statistics", sa.JSON(), nullable=False),
        sa.Column("histograms", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "exported_images",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("search_result_id", sa.BigInteger(), sa.ForeignKey("similarity_search_results.id"), nullable=True),
        sa.Column("window_id", sa.BigInteger(), sa.ForeignKey("windows.id"), nullable=True),
        sa.Column("image_type", sa.String(length=64), nullable=False),
        sa.Column("path", sa.String(length=512), nullable=False),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )


def downgrade() -> None:
    op.drop_table("exported_images")
    op.drop_table("analysis_results")
    op.drop_table("similarity_search_results")
    op.drop_table("embeddings")
    op.drop_index("ix_windows_lookup", table_name="windows")
    op.drop_table("windows")
    op.drop_index("ix_candles_symbol_timeframe_open", table_name="candles")
    op.drop_table("candles")
    op.drop_table("research_sessions")
    op.drop_table("timeframes")
    op.drop_table("symbols")

