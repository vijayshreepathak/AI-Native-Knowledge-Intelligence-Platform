"""Qdrant vector (embedding) search."""

import logging
import uuid
from typing import Any, Dict, List, Optional, Tuple

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.config import Settings

logger = logging.getLogger(__name__)


class VectorSearchService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client: Optional[AsyncQdrantClient] = None

    async def get_client(self) -> AsyncQdrantClient:
        if self._client is None:
            self._client = AsyncQdrantClient(url=self.settings.qdrant_url)
        return self._client

    async def ensure_collection(self) -> None:
        client = await self.get_client()
        collections = await client.get_collections()
        names = [c.name for c in collections.collections]
        if self.settings.qdrant_collection not in names:
            await client.create_collection(
                collection_name=self.settings.qdrant_collection,
                vectors_config=VectorParams(
                    size=self.settings.embedding_dimension,
                    distance=Distance.COSINE,
                ),
            )
            logger.info("Created Qdrant collection: %s", self.settings.qdrant_collection)

    async def upsert_chunks(
        self,
        article_id: str,
        chunks: List[Tuple[str, List[float], int]],
    ) -> List[str]:
        client = await self.get_client()
        await self.ensure_collection()

        points = []
        point_ids = []
        for content, embedding, chunk_index in chunks:
            point_id = str(uuid.uuid4())
            point_ids.append(point_id)
            points.append(
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload={
                        "article_id": article_id,
                        "chunk_index": chunk_index,
                        "content": content[:1000],
                    },
                )
            )

        await client.upsert(
            collection_name=self.settings.qdrant_collection,
            points=points,
        )
        return point_ids

    async def delete_by_article(self, article_id: str) -> None:
        client = await self.get_client()
        try:
            await client.delete(
                collection_name=self.settings.qdrant_collection,
                points_selector=Filter(
                    must=[FieldCondition(key="article_id", match=MatchValue(value=article_id))]
                ),
            )
        except Exception as e:
            logger.warning("Failed to delete vectors for article %s: %s", article_id, e)

    async def search(
        self,
        query_embedding: List[float],
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 50,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        client = await self.get_client()
        await self.ensure_collection()

        qdrant_filter = None
        if filters:
            conditions = []
            if filters.get("language"):
                conditions.append(
                    FieldCondition(key="language", match=MatchValue(value=filters["language"]))
                )
            if conditions:
                qdrant_filter = Filter(must=conditions)

        try:
            results = await client.search(
                collection_name=self.settings.qdrant_collection,
                query_vector=query_embedding,
                query_filter=qdrant_filter,
                limit=limit,
                with_payload=True,
            )
        except Exception as e:
            logger.error("Vector search error: %s", e)
            return []

        article_scores: Dict[str, Tuple[float, Dict]] = {}
        for hit in results:
            article_id = hit.payload.get("article_id", "")
            if not article_id:
                continue
            if article_id not in article_scores or hit.score > article_scores[article_id][0]:
                article_scores[article_id] = (
                    hit.score,
                    {
                        "chunk_content": hit.payload.get("content", ""),
                        "chunk_index": hit.payload.get("chunk_index", 0),
                    },
                )

        return [
            (aid, score, payload)
            for aid, (score, payload) in sorted(
                article_scores.items(), key=lambda x: x[1][0], reverse=True
            )
        ]

    async def close(self) -> None:
        if self._client:
            await self._client.close()
            self._client = None
