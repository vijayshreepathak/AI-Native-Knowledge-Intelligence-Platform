"""Article indexing pipeline service."""

import logging
import re
import time
import uuid
from datetime import datetime
from typing import List, Optional, Tuple
from uuid import UUID

from bs4 import BeautifulSoup
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models.database import EntityType, IndexStatus, IndexingJob
from app.repositories.article_repository import ArticleRepository
from app.repositories.entity_repository import EntityRepository
from app.services.embeddings.embedding_service import EmbeddingService
from app.services.ner.ner_service import NERService
from app.services.entity.entity_resolution import EntityResolutionEngine
from app.services.graph.knowledge_graph import KnowledgeGraphService
from app.services.search.bm25_service import BM25SearchService
from app.services.search.vector_service import VectorSearchService

logger = logging.getLogger(__name__)

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64


class IndexingService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.article_repo = ArticleRepository()
        self.entity_repo = EntityRepository()
        self.ner = NERService()
        self.embeddings = EmbeddingService(settings)
        self.entity_resolver = EntityResolutionEngine()
        self.graph = KnowledgeGraphService(settings)
        self.bm25 = BM25SearchService(settings)
        self.vector = VectorSearchService(settings)

    def _clean_content(self, content: str) -> str:
        if "<" in content and ">" in content:
            soup = BeautifulSoup(content, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            content = soup.get_text(separator="\n")
        content = re.sub(r"\n{3,}", "\n\n", content)
        content = re.sub(r"[ \t]+", " ", content)
        return content.strip()

    def _extract_headings(self, content: str) -> List[str]:
        headings = []
        if "<" in content:
            soup = BeautifulSoup(content, "html.parser")
            for tag in soup.find_all(["h1", "h2", "h3", "h4"]):
                headings.append(tag.get_text(strip=True))
        else:
            for line in content.split("\n"):
                if line.startswith("#"):
                    headings.append(line.lstrip("#").strip())
        return headings[:20]

    def _chunk_text(self, text: str) -> List[str]:
        words = text.split()
        if len(words) <= CHUNK_SIZE:
            return [text]

        chunks = []
        start = 0
        while start < len(words):
            end = min(start + CHUNK_SIZE, len(words))
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            if end >= len(words):
                break
            start = end - CHUNK_OVERLAP
        return chunks

    async def create_job(
        self,
        session: AsyncSession,
        article_id: UUID,
    ) -> IndexingJob:
        job = IndexingJob(
            article_id=article_id,
            status=IndexStatus.PENDING,
            stage="queued",
        )
        session.add(job)
        await session.flush()
        return job

    async def index_article(
        self,
        session: AsyncSession,
        article_id: UUID,
        job_id: Optional[UUID] = None,
    ) -> bool:
        start = time.perf_counter()
        article = await self.article_repo.get_by_id(session, article_id)
        if not article:
            return False

        job = None
        if job_id:
            from sqlalchemy import select
            result = await session.execute(
                select(IndexingJob).where(IndexingJob.id == job_id)
            )
            job = result.scalar_one_or_none()

        try:
            await self.article_repo.update_index_status(
                session, article_id, IndexStatus.PROCESSING
            )
            if job:
                job.status = IndexStatus.PROCESSING
                job.started_at = datetime.utcnow()
                job.stage = "cleaning"

            cleaned = self._clean_content(article.content)
            article.content = cleaned
            article.headings = self._extract_headings(article.content)
            word_count = len(cleaned.split())
            article.reading_time_minutes = max(1, word_count // 200)
            article.summary = cleaned[:500] + ("..." if len(cleaned) > 500 else "")

            if job:
                job.stage = "chunking"
            chunks = self._chunk_text(cleaned)

            if job:
                job.stage = "ner"
            entities = self.ner.extract_entities(cleaned)
            keywords = self.ner.extract_keywords(cleaned)

            article.keywords = keywords
            entity_names = []
            article_entity_ids = []

            for ent in entities:
                entity, confidence = await self.entity_resolver.resolve(
                    session, ent.text, ent.entity_type
                )
                if entity is None:
                    entity, _ = await self.entity_repo.find_or_create(
                        session, ent.text, ent.entity_type
                    )
                entity_names.append(entity.canonical_name)
                article_entity_ids.append(entity.id)
                await self.entity_repo.add_mention(
                    session,
                    entity.id,
                    article_id,
                    ent.text,
                    ent.start,
                    ent.end,
                    ent.confidence,
                )
                await self.graph.upsert_entity_node(
                    str(entity.id), entity.canonical_name, entity.entity_type.value
                )
                await self.graph.link_entity_to_article(
                    str(entity.id), str(article_id), ent.text
                )

            await self.graph.upsert_article_node(
                str(article_id), article.title, article.source
            )

            for i, eid1 in enumerate(article_entity_ids):
                for eid2 in article_entity_ids[i + 1 :]:
                    await self.entity_repo.add_relationship(session, eid1, eid2)
                    await self.graph.create_relationship(str(eid1), str(eid2))

            if job:
                job.stage = "embeddings"
            chunk_embeddings = self.embeddings.encode(chunks)

            if job:
                job.stage = "vector_store"
            await self.vector.delete_by_article(str(article_id))
            chunk_data = [
                (chunk, emb, idx) for idx, (chunk, emb) in enumerate(zip(chunks, chunk_embeddings))
            ]
            point_ids = await self.vector.upsert_chunks(str(article_id), chunk_data)

            if job:
                job.stage = "opensearch"
            await self.bm25.index_document(
                {
                    "article_id": str(article_id),
                    "title": article.title,
                    "content": cleaned,
                    "summary": article.summary,
                    "author": article.author or "",
                    "source": article.source or "",
                    "category": article.category or "",
                    "language": article.language,
                    "keywords": keywords,
                    "headings": article.headings or [],
                    "entities": entity_names,
                    "entity_names": entity_names,
                    "published_at": (
                        article.published_at.isoformat() if article.published_at else None
                    ),
                    "reading_time_minutes": article.reading_time_minutes,
                }
            )

            chunk_records = [
                (chunks[i], len(chunks[i].split()), point_ids[i] if i < len(point_ids) else None)
                for i in range(len(chunks))
            ]
            await self.article_repo.add_chunks(session, article_id, chunk_records)

            await self.article_repo.update_index_status(
                session, article_id, IndexStatus.COMPLETED
            )

            duration = (time.perf_counter() - start) * 1000
            if job:
                job.status = IndexStatus.COMPLETED
                job.stage = "done"
                job.completed_at = datetime.utcnow()
                job.duration_ms = duration

            logger.info("Indexed article %s in %.0fms", article_id, duration)
            return True

        except Exception as e:
            logger.error("Indexing failed for %s: %s", article_id, e)
            await self.article_repo.update_index_status(
                session, article_id, IndexStatus.FAILED, str(e)
            )
            if job:
                job.status = IndexStatus.FAILED
                job.error_message = str(e)
                job.completed_at = datetime.utcnow()
            return False

    async def index_new_article(
        self,
        session: AsyncSession,
        title: str,
        content: str,
        author: Optional[str] = None,
        source: Optional[str] = None,
        source_url: Optional[str] = None,
        category: Optional[str] = None,
        language: str = "en",
        published_at: Optional[datetime] = None,
    ) -> Tuple[UUID, UUID]:
        article = await self.article_repo.create(
            session,
            title=title,
            content=content,
            author=author,
            source=source,
            source_url=source_url,
            category=category,
            language=language,
            published_at=published_at,
        )
        job = await self.create_job(session, article.id)
        await session.commit()
        return article.id, job.id
