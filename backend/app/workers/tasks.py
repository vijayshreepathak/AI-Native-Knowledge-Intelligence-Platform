"""Background Celery tasks."""

import asyncio
import logging
from uuid import UUID

from app.config import get_settings
from app.core.database import AsyncSessionLocal
from app.services.indexing.indexing_service import IndexingService
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


def _run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@celery_app.task(bind=True, max_retries=3, default_retry_delay=30)
def index_article_task(self, article_id: str, job_id: str | None = None):
    async def _index():
        settings = get_settings()
        service = IndexingService(settings)
        async with AsyncSessionLocal() as session:
            success = await service.index_article(
                session,
                UUID(article_id),
                UUID(job_id) if job_id else None,
            )
            await session.commit()
            return success

    try:
        return _run_async(_index())
    except Exception as exc:
        logger.error("Indexing task failed: %s", exc)
        raise self.retry(exc=exc)


@celery_app.task
def refresh_trending_cache():
    async def _refresh():
        from app.core.redis import get_redis
        from app.repositories.history_repository import HistoryRepository

        async with AsyncSessionLocal() as session:
            repo = HistoryRepository()
            trending = await repo.get_trending(session, limit=20)
            redis = await get_redis()
            data = [{"query": t.query, "count": t.search_count} for t in trending]
            import json
            await redis.setex("trending:searches", 600, json.dumps(data))

    _run_async(_refresh())
