from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from pattern_find.domain.exceptions import ExternalServiceError, ValidationError
from pattern_find.infrastructure.config import Settings
from pattern_find.infrastructure.models import (
    AnalysisResultModel,
    CandleModel,
    EmbeddingModel,
    ExportedImageModel,
    ResearchSessionModel,
    SimilaritySearchResultModel,
    WindowModel,
)
from pattern_find.infrastructure.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


class CleanupService:
    def __init__(self, settings: Settings, vector_store: QdrantVectorStore):
        self.settings = settings
        self.vector_store = vector_store

    async def cleanup(
        self,
        session: AsyncSession,
        target: str,
        *,
        delete_files: bool = True,
        delete_qdrant: bool = True,
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "target": target,
            "deleted": {},
            "files": {"deleted": 0, "missing": 0, "skipped": 0},
            "qdrant": {"collections_deleted": []},
            "warnings": [],
        }
        if target in {"images", "searches", "windows", "candles", "sessions", "research", "all"}:
            summary["deleted"]["images"] = await self._delete_images(session, delete_files, summary)
        if target in {"analyses", "searches", "windows", "candles", "sessions", "research", "all"}:
            summary["deleted"]["analyses"] = await self._delete_model(session, AnalysisResultModel)
        if target in {"searches", "windows", "candles", "sessions", "research", "all"}:
            summary["deleted"]["searches"] = await self._delete_model(session, SimilaritySearchResultModel)
        if target in {"embeddings", "windows", "candles", "research", "all"}:
            summary["deleted"]["embeddings"] = await self._delete_model(session, EmbeddingModel)
        if target in {"windows", "candles", "research", "all"}:
            summary["deleted"]["windows"] = await self._delete_model(session, WindowModel)
        if target in {"candles", "all"}:
            summary["deleted"]["candles"] = await self._delete_model(session, CandleModel)
        if target in {"sessions", "all"}:
            summary["deleted"]["sessions"] = await self._delete_model(session, ResearchSessionModel)
        if target in {"vectors", "embeddings", "windows", "candles", "research", "all"} and delete_qdrant:
            await self._delete_qdrant_collections(summary)
        return summary

    async def _delete_model(self, session: AsyncSession, model: type[Any]) -> int:
        count = int(await session.scalar(select(func.count()).select_from(model)) or 0)
        if count:
            await session.execute(delete(model))
        return count

    async def _delete_images(self, session: AsyncSession, delete_files: bool, summary: dict[str, Any]) -> int:
        images = list(await session.scalars(select(ExportedImageModel)))
        if delete_files:
            for image in images:
                self._delete_image_file(image.path, summary)
        if images:
            await session.execute(delete(ExportedImageModel))
        return len(images)

    def _delete_image_file(self, image_path: str, summary: dict[str, Any]) -> None:
        try:
            path = self.safe_export_path(image_path)
        except ValidationError as exc:
            logger.warning("skipping unsafe exported image path %s: %s", image_path, exc)
            summary["files"]["skipped"] += 1
            summary["warnings"].append(str(exc))
            return
        if not path.exists():
            summary["files"]["missing"] += 1
            return
        if not path.is_file():
            summary["files"]["skipped"] += 1
            summary["warnings"].append(f"Skipped non-file export path: {path}")
            return
        try:
            path.unlink()
        except OSError as exc:
            summary["files"]["skipped"] += 1
            summary["warnings"].append(f"Could not delete export file {path}: {exc}")
            return
        summary["files"]["deleted"] += 1

    def safe_export_path(self, image_path: str) -> Path:
        export_root = Path(self.settings.exports.folder).resolve()
        raw_path = Path(image_path)
        candidate = raw_path if raw_path.is_absolute() else Path.cwd() / raw_path
        resolved = candidate.resolve()
        try:
            resolved.relative_to(export_root)
        except ValueError as exc:
            raise ValidationError(f"Refusing to delete outside export folder: {image_path}") from exc
        return resolved

    async def _delete_qdrant_collections(self, summary: dict[str, Any]) -> None:
        try:
            deleted = await self.vector_store.delete_prefixed_collections()
        except ExternalServiceError as exc:
            warning = f"Qdrant cleanup skipped: {exc}"
            logger.warning(warning)
            summary["warnings"].append(warning)
            return
        summary["qdrant"]["collections_deleted"] = deleted
