"""Article repository."""

import re
import uuid
from datetime import datetime
from typing import List, Optional
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.database import Article, ArticleChunk, EntityMention, IndexStatus
from app.utils.text import slugify as _slugify, unique_slug


def slugify(text: str) -> str:
    return _slugify(text)


class ArticleRepository:
    async def create(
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
    ) -> Article:
        base_slug = slugify(title)
        slug = unique_slug(base_slug)
        word_count = len(content.split())
        reading_time = max(1, word_count // 200)

        article = Article(
            title=title,
            slug=slug,
            content=content,
            author=author,
            source=source,
            source_url=source_url,
            category=category,
            language=language,
            published_at=published_at or datetime.utcnow(),
            reading_time_minutes=reading_time,
            index_status=IndexStatus.PENDING,
        )
        session.add(article)
        await session.flush()
        return article

    async def get_by_ids(self, session: AsyncSession, article_ids: List[UUID]) -> List[Article]:
        if not article_ids:
            return []
        result = await session.execute(
            select(Article)
            .options(
                selectinload(Article.entity_mentions).selectinload(EntityMention.entity),
            )
            .where(Article.id.in_(article_ids))
        )
        articles = list(result.scalars().all())
        order = {aid: i for i, aid in enumerate(article_ids)}
        articles.sort(key=lambda a: order.get(a.id, 999))
        return articles

    async def get_by_id(self, session: AsyncSession, article_id: UUID) -> Optional[Article]:
        result = await session.execute(
            select(Article)
            .options(
                selectinload(Article.entity_mentions).selectinload(EntityMention.entity),
                selectinload(Article.chunks),
            )
            .where(Article.id == article_id)
        )
        return result.scalar_one_or_none()

    async def get_by_slug(self, session: AsyncSession, slug: str) -> Optional[Article]:
        result = await session.execute(
            select(Article)
            .options(
                selectinload(Article.entity_mentions).selectinload(EntityMention.entity),
                selectinload(Article.chunks),
            )
            .where(Article.slug == slug)
        )
        return result.scalar_one_or_none()

    async def list_articles(
        self,
        session: AsyncSession,
        page: int = 1,
        page_size: int = 20,
        category: Optional[str] = None,
    ) -> tuple[List[Article], int]:
        query = select(Article).where(Article.index_status == IndexStatus.COMPLETED)
        count_query = select(func.count(Article.id)).where(Article.index_status == IndexStatus.COMPLETED)

        if category:
            query = query.where(Article.category == category)
            count_query = count_query.where(Article.category == category)

        total = (await session.execute(count_query)).scalar() or 0
        result = await session.execute(
            query.order_by(Article.published_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(result.scalars().all()), total

    async def update_index_status(
        self,
        session: AsyncSession,
        article_id: UUID,
        status: IndexStatus,
        error: Optional[str] = None,
    ) -> None:
        article = await self.get_by_id(session, article_id)
        if article:
            article.index_status = status
            article.index_error = error
            await session.flush()

    async def add_chunks(
        self,
        session: AsyncSession,
        article_id: UUID,
        chunks: List[tuple[str, int, Optional[str]]],
    ) -> List[ArticleChunk]:
        chunk_objects = []
        for idx, (content, token_count, qdrant_id) in enumerate(chunks):
            chunk = ArticleChunk(
                article_id=article_id,
                chunk_index=idx,
                content=content,
                token_count=token_count,
                qdrant_point_id=qdrant_id,
            )
            session.add(chunk)
            chunk_objects.append(chunk)
        await session.flush()
        return chunk_objects

    async def get_related(
        self,
        session: AsyncSession,
        article_id: UUID,
        limit: int = 5,
    ) -> List[Article]:
        article = await self.get_by_id(session, article_id)
        if not article:
            return []

        entity_ids = [m.entity_id for m in article.entity_mentions]
        if not entity_ids:
            result = await session.execute(
                select(Article)
                .where(Article.id != article_id, Article.index_status == IndexStatus.COMPLETED)
                .order_by(Article.published_at.desc())
                .limit(limit)
            )
            return list(result.scalars().all())

        subq = (
            select(EntityMention.article_id, func.count(EntityMention.id).label("shared"))
            .where(EntityMention.entity_id.in_(entity_ids), EntityMention.article_id != article_id)
            .group_by(EntityMention.article_id)
            .order_by(func.count(EntityMention.id).desc())
            .limit(limit)
        )
        result = await session.execute(subq)
        article_ids = [row[0] for row in result.all()]
        if not article_ids:
            return []

        articles_result = await session.execute(select(Article).where(Article.id.in_(article_ids)))
        return list(articles_result.scalars().all())

    async def count_by_status(self, session: AsyncSession) -> dict:
        result = await session.execute(
            select(Article.index_status, func.count(Article.id)).group_by(Article.index_status)
        )
        return {str(status.value): count for status, count in result.all()}

    async def total_count(self, session: AsyncSession) -> int:
        result = await session.execute(select(func.count(Article.id)))
        return result.scalar() or 0
