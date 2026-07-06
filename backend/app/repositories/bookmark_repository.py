"""Bookmark repository."""

from typing import List, Optional
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.database import Article, Bookmark


class BookmarkRepository:
    async def create(
        self,
        session: AsyncSession,
        user_id: str,
        article_id: UUID,
        notes: Optional[str] = None,
    ) -> Bookmark:
        existing = await self.get_by_user_and_article(session, user_id, article_id)
        if existing:
            return existing

        bookmark = Bookmark(user_id=user_id, article_id=article_id, notes=notes)
        session.add(bookmark)
        await session.flush()
        return bookmark

    async def delete(self, session: AsyncSession, user_id: str, bookmark_id: UUID) -> bool:
        result = await session.execute(
            select(Bookmark).where(Bookmark.id == bookmark_id, Bookmark.user_id == user_id)
        )
        bookmark = result.scalar_one_or_none()
        if bookmark:
            await session.delete(bookmark)
            await session.flush()
            return True
        return False

    async def get_by_user_and_article(
        self,
        session: AsyncSession,
        user_id: str,
        article_id: UUID,
    ) -> Optional[Bookmark]:
        result = await session.execute(
            select(Bookmark).where(Bookmark.user_id == user_id, Bookmark.article_id == article_id)
        )
        return result.scalar_one_or_none()

    async def list_by_user(
        self,
        session: AsyncSession,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> List[Bookmark]:
        result = await session.execute(
            select(Bookmark)
            .where(Bookmark.user_id == user_id)
            .order_by(Bookmark.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(result.scalars().all())

    async def get_with_articles(
        self,
        session: AsyncSession,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> List[tuple[Bookmark, Article]]:
        result = await session.execute(
            select(Bookmark, Article)
            .join(Article, Article.id == Bookmark.article_id)
            .where(Bookmark.user_id == user_id)
            .order_by(Bookmark.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(result.all())
