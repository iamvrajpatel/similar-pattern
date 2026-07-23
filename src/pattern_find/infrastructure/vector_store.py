from __future__ import annotations

from typing import Any
import numpy as np
import socket
from urllib.parse import urlparse
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client import AsyncQdrantClient, models

from pattern_find.domain.exceptions import ExternalServiceError
from pattern_find.domain.entities import SearchMatch
from pattern_find.infrastructure.config import QdrantSettings


METRIC_TO_QDRANT = {
    "cosine": models.Distance.COSINE,
    "euclidean": models.Distance.EUCLID,
    "inner_product": models.Distance.DOT,
}


class QdrantVectorStore:
    def __init__(self, settings: QdrantSettings):
        self.settings = settings
        self.client = AsyncQdrantClient(
            url=settings.url,
            timeout=settings.timeout_seconds,
            check_compatibility=False,
        )

    def collection_name(self, model_name: str, dimension: int, metric: str) -> str:
        safe_metric = metric.replace("_", "-")
        return f"{self.settings.collection_prefix}_{model_name}_{dimension}_{safe_metric}"

    async def close(self) -> None:
        close = getattr(self.client, "close", None)
        if close is not None:
            result = close()
            if hasattr(result, "__await__"):
                await result

    async def require_available(self) -> None:
        await self._ensure_reachable()

    async def delete_prefixed_collections(self) -> list[str]:
        await self._ensure_reachable()
        try:
            collections = await self.client.get_collections()
            names = [collection.name for collection in collections.collections]
            selected = [name for name in names if name.startswith(self.settings.collection_prefix)]
            for name in selected:
                await self.client.delete_collection(collection_name=name)
        except (ResponseHandlingException, UnexpectedResponse) as exc:
            raise ExternalServiceError(
                self._qdrant_error_message(exc)
            ) from exc
        return selected

    async def ensure_collection(self, collection: str, dimension: int, metric: str) -> None:
        await self._ensure_reachable()
        try:
            existing = await self.client.collection_exists(collection)
        except (ResponseHandlingException, UnexpectedResponse) as exc:
            raise ExternalServiceError(
                self._qdrant_error_message(exc)
            ) from exc
        if existing:
            return
        try:
            await self.client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=dimension,
                    distance=METRIC_TO_QDRANT[metric],
                    on_disk=True,
                ),
            )
        except (ResponseHandlingException, UnexpectedResponse) as exc:
            raise ExternalServiceError(
                self._qdrant_error_message(exc)
            ) from exc

    async def upsert(
        self,
        collection: str,
        vectors: np.ndarray,
        point_ids: list[str],
        payloads: list[dict[str, Any]],
    ) -> None:
        await self._ensure_reachable()
        points = [
            models.PointStruct(id=point_id, vector=vector.astype(float).tolist(), payload=payload)
            for point_id, vector, payload in zip(point_ids, vectors, payloads, strict=True)
        ]
        try:
            await self.client.upsert(collection_name=collection, points=points, wait=True)
        except (ResponseHandlingException, UnexpectedResponse) as exc:
            raise ExternalServiceError(
                self._qdrant_error_message(exc)
            ) from exc

    async def search(
        self,
        collection: str,
        vector: np.ndarray,
        top_k: int,
        metric: str,
        regime_filter: dict[str, str] | None = None,
        min_similarity: float | None = None,
    ) -> list[SearchMatch]:
        await self._ensure_reachable()
        query_filter = self._build_filter(regime_filter)
        try:
            query_vector = vector.astype(float).tolist()
            if hasattr(self.client, "search"):
                scored = await self.client.search(
                    collection_name=collection,
                    query_vector=query_vector,
                    query_filter=query_filter,
                    limit=top_k,
                    score_threshold=min_similarity if metric != "euclidean" else None,
                    with_payload=True,
                )
            else:
                response = await self.client.query_points(
                    collection_name=collection,
                    query=query_vector,
                    query_filter=query_filter,
                    limit=top_k,
                    score_threshold=min_similarity if metric != "euclidean" else None,
                    with_payload=True,
                )
                scored = response.points
        except (ResponseHandlingException, UnexpectedResponse) as exc:
            raise ExternalServiceError(
                self._qdrant_error_message(exc)
            ) from exc
        matches: list[SearchMatch] = []
        for point in scored:
            payload = dict(point.payload or {})
            matches.append(
                SearchMatch(
                    point_id=str(point.id),
                    window_id=payload.get("window_id"),
                    score=float(point.score),
                    payload=payload,
                )
            )
        return matches

    async def _ensure_reachable(self) -> None:
        try:
            self._socket_check()
        except (TimeoutError, OSError, ValueError) as exc:
            raise ExternalServiceError(
                "Qdrant is not reachable at "
                f"{self.settings.url}. Start it before embedding or similarity search."
            ) from exc

    def _socket_check(self) -> None:
        parsed = urlparse(self.settings.url)
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 6333)
        if not host:
            raise ValueError(f"Invalid Qdrant URL: {self.settings.url}")
        with socket.create_connection((host, port), timeout=self.settings.timeout_seconds):
            return

    def _qdrant_error_message(self, exc: Exception) -> str:
        if isinstance(exc, UnexpectedResponse):
            return f"Qdrant rejected the vector request: {exc}"
        return "Qdrant is not reachable. Start Qdrant on the configured URL before embedding/searching vectors."

    @staticmethod
    def _build_filter(regime_filter: dict[str, str] | None) -> models.Filter | None:
        if not regime_filter:
            return None
        conditions = [
            models.FieldCondition(key=f"regime.{key}", match=models.MatchValue(value=value))
            for key, value in regime_filter.items()
            if value
        ]
        if not conditions:
            return None
        return models.Filter(must=conditions)
