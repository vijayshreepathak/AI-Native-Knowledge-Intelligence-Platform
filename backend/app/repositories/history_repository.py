"""Search history repository."""

from typing import List, Optional
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import SearchAnalytics, SearchHistory


class HistoryRepository:
    async def add(
        self,
        session: AsyncSession,
        user_id: str,
        query: str,
        filters: dict,
        result_count: int,
        latency_ms: float,
    ) -> SearchHistory:
        entry = SearchHistory(
            user_id=user_id,
            query=query,
            filters=filters,
            result_count=result_count,
            latency_ms=latency_ms,
        )
        session.add(entry)
        await self._update_analytics(session, query, latency_ms)
        await session.flush()
        return entry

    async def _update_analytics(
        self,
        session: AsyncSession,
        query: str,
        latency_ms: float,
    ) -> None:
        result = await session.execute(
            select(SearchAnalytics).where(SearchAnalytics.query == query.lower())
        )
        existing = result.scalar_one_or_none()
        if existing:
            existing.search_count += 1
            existing.avg_latency_ms = (
                existing.avg_latency_ms * (existing.search_count - 1) + latency_ms
            ) / existing.search_count
        else:
            analytics = SearchAnalytics(
                query=query.lower(),
                search_count=1,
                avg_latency_ms=latency_ms,
            )
            session.add(analytics)

    async def get_recent(
        self,
        session: AsyncSession,
        user_id: str,
        limit: int = 10,
    ) -> List[SearchHistory]:
        result = await session.execute(
            select(SearchHistory)
            .where(SearchHistory.user_id == user_id)
            .order_by(SearchHistory.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_popular(self, session: AsyncSession, limit: int = 10) -> List[SearchAnalytics]:
        result = await session.execute(
            select(SearchAnalytics).order_by(SearchAnalytics.search_count.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def get_trending(self, session: AsyncSession, limit: int = 10) -> List[SearchAnalytics]:
        result = await session.execute(
            select(SearchAnalytics)
            .order_by(SearchAnalytics.updated_at.desc(), SearchAnalytics.search_count.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def total_searches(self, session: AsyncSession) -> int:
        result = await session.execute(select(func.sum(SearchAnalytics.search_count)))
        return result.scalar() or 0

    async def avg_latency(self, session: AsyncSession) -> float:
        result = await session.execute(select(func.avg(SearchAnalytics.avg_latency_ms)))
        return result.scalar() or 0.0

    async def top_keywords(self, session: AsyncSession, limit: int = 20) -> List[SearchAnalytics]:
        result = await session.execute(
            select(SearchAnalytics).order_by(SearchAnalytics.search_count.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def delete(self, session: AsyncSession, user_id: str, history_id: UUID) -> bool:
        result = await session.execute(
            select(SearchHistory).where(
                SearchHistory.id == history_id, SearchHistory.user_id == user_id
            )
        )
        entry = result.scalar_one_or_none()
        if entry:
            await session.delete(entry)
            await session.flush()
            return True
        return False

    async def clear(self, session: AsyncSession, user_id: str) -> int:
        result = await session.execute(
            select(SearchHistory).where(SearchHistory.user_id == user_id)
        )
        entries = list(result.scalars().all())
        for entry in entries:
            await session.delete(entry)
        await session.flush()
        return len(entries)
